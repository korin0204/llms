"""CLIエントリポイント。

実行例:

- 単発:
  python -m agent_app --question "..."

- 対話:
  python -m agent_app

（LLM初心者向け）
- ここは“アプリの入口”です。
- 実際のエージェント定義は agents.py、グラフは graph.py にあります。
- 設定は config.py から読み込みます。
"""

from __future__ import annotations

import argparse

from langchain_core.messages import HumanMessage

from .agents import (
    build_meta_augmenter,
    build_advisor_agent,
    build_critic_agent,
    build_fact_checker,
    build_judge,
    build_private_llm,
    build_private_agent,
    build_public_llm,
    build_reviser_agent,
    build_router,
    build_web_agent,
)
from .config import load_settings
from .graph import AgentState, build_graph, build_supervisor_graph
from .knowledge import build_private_rag_index


def run_once(
    question: str,
    *,
    mode: str = "auto",
    max_iterations: int = 3,
    flow: str = "router",
) -> str:
    """1回だけ質問して最終回答文字列を返す。"""

    settings = load_settings()

    private_llm = build_private_llm(
        google_api_key=settings.google_api_key,
        model=settings.gemini_model_private,
    )
    public_llm = build_public_llm(
        google_api_key=settings.google_api_key,
        model=settings.gemini_model_public,
    )

    private_agent = build_private_agent(
        llm=private_llm,
        docs_dir=settings.private_docs_dir,
        enable_rag=settings.enable_rag,
        chroma_dir=settings.chroma_dir,
        google_api_key=settings.google_api_key,
        embedding_model=settings.gemini_embedding_model,
        notion_api_key=settings.notion_api_key,
        notion_database_id=settings.notion_database_id,
        notion_page_ids=settings.notion_page_ids,
    )
    web_agent = build_web_agent(llm=public_llm, tavily_api_key=settings.tavily_api_key)
    advisor_agent = build_advisor_agent(llm=public_llm)

    # Router/critic/fact-check/reviser/judge は public_llm（=Gemini）で統一
    router = build_router(llm=public_llm)
    critic_agent = build_critic_agent(llm=public_llm)
    fact_checker = build_fact_checker(llm=public_llm)
    reviser_agent = build_reviser_agent(llm=public_llm)
    judge = build_judge(llm=public_llm)

    if settings.enable_meta_agent:
        meta_augmenter = build_meta_augmenter(
            llm=public_llm,
            private_docs_dir=settings.private_docs_dir,
            prompt_extra=settings.meta_agent_prompt_extra,
            assume_latest=settings.meta_agent_assume_latest,
            default_recency_days=settings.meta_agent_default_recency_days,
        )
    else:
        meta_augmenter = lambda q: {"action": "none", "filters": {}, "confidence": 1.0, "reason": "meta agent disabled"}

    if flow == "supervisor":
        graph = build_supervisor_graph(
            meta_augmenter=meta_augmenter,
            supervisor_llm=public_llm,
            private_agent=private_agent,
            web_agent=web_agent,
            advisor_agent=advisor_agent,
        )
    else:
        graph = build_graph(
            meta_augmenter=meta_augmenter,
            router=router,
            private_agent=private_agent,
            web_agent=web_agent,
            advisor_agent=advisor_agent,
            critic_agent=critic_agent,
            fact_checker=fact_checker,
            reviser_agent=reviser_agent,
            judge=judge,
        )

    state: AgentState = {
        "messages": [HumanMessage(content=question)],
        "private_summary": "",
        "web_summary": "",
        "route": mode if mode in {"search", "analysis"} else "auto",
        "route_decision": None,
        "draft": "",
        "critic": "",
        "fact_report": None,
        "iteration": 0,
        "max_iterations": max(1, int(max_iterations)),
        "pending_web_queries": [],
        "final_answer": "",

        "meta_decision": None,
        "stop_early": False,

        # supervisor flow fields (ignored by router flow)
        "next": "",
        "supervisor_steps": 0,
        "supervisor_max_steps": 6,
    }

    out = graph.invoke(state)

    # routed/analysisではfinal_answerが入る
    if out.get("final_answer"):
        return out["final_answer"]
    return out["messages"][-1].content


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab multi-agent advisor (Gemini + Tavily)")
    parser.add_argument(
        "--build-rag",
        action="store_true",
        help="Build/sync the private RAG index (.chroma) only, then exit",
    )
    parser.add_argument("--question", type=str, default=None, help="Ask a single question")
    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "search", "analysis"],
        help="Routing mode: auto (router decides), search (one-shot), analysis (iterative)",
    )
    parser.add_argument(
        "--flow",
        type=str,
        default="router",
        choices=["router", "supervisor"],
        help="Workflow type: router (existing) or supervisor (supervisor-managed multi-agent loop)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=3,
        help="Max refinement iterations in analysis mode",
    )
    args = parser.parse_args()

    if args.build_rag:
        # RAGインデックス作成だけを行う（LLMエージェントは回さない）
        settings = load_settings(require_tavily=False)
        report = build_private_rag_index(
            docs_dir=settings.private_docs_dir,
            chroma_dir=settings.chroma_dir,
            google_api_key=settings.google_api_key,
            embedding_model=settings.gemini_embedding_model,
            notion_api_key=settings.notion_api_key,
            notion_database_id=settings.notion_database_id,
            notion_page_ids=settings.notion_page_ids,
        )
        print("RAG index build report:")
        for k, v in report.items():
            print(f"- {k}: {v}")
        return

    if args.question:
        print(run_once(args.question, mode=args.mode, max_iterations=args.max_iterations, flow=args.flow))
        return

    # 対話モード
    print("Enter your question. Type 'exit' to quit.")
    while True:
        q = input("> ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break
        try:
            answer = run_once(q, mode=args.mode, max_iterations=args.max_iterations, flow=args.flow)
            print("\n" + answer + "\n")
        except Exception as e:
            # 初心者向けに、落ちた理由をそのまま表示
            print(f"ERROR: {e}")
            print("Hint: check your .env (see .env.example).")


if __name__ == "__main__":
    main()
