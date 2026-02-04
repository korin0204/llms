"""CLIエントリポイント。

実行例:

- 単発:
  python -m agent_app --question "..."

- 対話:
  python -m agent_app

（LLM初心者向け）
- ここは“アプリの入口”です。
- 実際のエージェント定義は agent_impl/、グラフは graph_router.py / graph_supervisor.py にあります。
- 設定は config.py から読み込みます。
"""

from __future__ import annotations

import argparse
from typing import Tuple, Optional

from langchain_core.messages import HumanMessage

from .agent_impl.common import build_private_llm, build_public_llm
from .agent_impl.meta import build_meta_augmenter
from .agent_impl.advisor import build_advisor_agent
from .agent_impl.critic import build_critic_agent, build_verifier_agent
from .agent_impl.fact_check import build_fact_checker
from .agent_impl.judge import build_judge
from .agent_impl.private import build_private_agent
from .agent_impl.reviser import build_reviser_agent
from .agent_impl.router import build_router
from .agent_impl.web import build_web_agent
from .agent_impl.user_interaction import UserInteractionAgent, build_user_interaction_agent
from .config import load_settings
from .graph_state import AgentState
from .graph_router import build_graph
from .graph_supervisor import build_supervisor_graph
from .knowledge import build_private_rag_index


def run_once(
    question: str,
    *,
    mode: str = "auto",
    max_iterations: int = 3,
    flow: str = "router",
    user_agent: Optional[UserInteractionAgent] = None,
    conversation_history: Optional[list] = None,
    asked_clarifications: Optional[set] = None,
) -> Tuple[str, list]:
    """1回だけ質問して最終回答文字列を返す。

    user_agent が渡された場合、clarificationが必要なら対話して継続する。
    conversation_history があれば過去の会話を引き継ぐ。
    asked_clarifications は同じカテゴリの質問を何度も聞かないための記録。

    Returns:
        (answer, updated_history)
    """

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
    verifier_agent = build_verifier_agent(
        llm=public_llm,
        docs_dir=settings.private_docs_dir,
        enable_rag=settings.enable_rag,
        chroma_dir=settings.chroma_dir,
        google_api_key=settings.google_api_key,
        embedding_model=settings.gemini_embedding_model,
        notion_api_key=settings.notion_api_key,
        notion_database_id=settings.notion_database_id,
        notion_page_ids=settings.notion_page_ids,
        tavily_api_key=settings.tavily_api_key,
    )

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
            critic_agent=verifier_agent,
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

    # 会話履歴の初期化
    history = list(conversation_history) if conversation_history else []
    asked = asked_clarifications if asked_clarifications is not None else set()

    # 今回の質問を履歴に追加
    history.append({"role": "user", "content": question})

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
        "supervisor_max_steps": 5,
        "supervisor_check": None,
        "last_private_summary": "",
        "last_web_summary": "",
        "no_new_info_workers": [],
        "worker_last_input": {},
    }

    # 過去の会話コンテキストを追加（直近5ターンまで）
    if len(history) > 1:
        context_turns = history[-11:-1]  # 直近5往復（user+assistant）
        if context_turns:
            context_text = "\n".join(
                f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content'][:200]}"
                for t in context_turns
            )
            state["messages"].insert(0, HumanMessage(content=f"[Previous conversation]\n{context_text}\n\n[Current question]"))

    # clarification ループ（user_agentがある場合のみ）
    max_clarifications = 3
    for _ in range(max_clarifications):
        out = graph.invoke(state)

        # stop_early かつ final_answer が質問形式 → clarification
        if out.get("stop_early") and user_agent is not None:
            clarification_q = (out.get("final_answer") or "").strip()
            # 同じカテゴリの質問は1回のみ
            clarification_key = clarification_q[:30]  # 質問の先頭30文字をキーに
            if clarification_q and clarification_q.endswith("？") and clarification_key not in asked:
                asked.add(clarification_key)
                user_reply = user_agent.ask_user(clarification_q)
                if not user_reply:
                    # ユーザが回答しなかった場合は終了
                    break
                # 元の質問 + ユーザ回答 で再実行
                augmented = f"{question}\n\n（補足: {user_reply}）"
                state["messages"] = [HumanMessage(content=augmented)]
                state["stop_early"] = False
                state["final_answer"] = ""
                state["meta_decision"] = None
                continue

        # 通常終了
        break

    # 回答を履歴に追加
    answer = out.get("final_answer") or (out["messages"][-1].content if out.get("messages") else "")
    history.append({"role": "assistant", "content": answer})

    return answer, history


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

    # ユーザ対話エージェントを構築
    user_agent = build_user_interaction_agent(prompt_prefix="> ")

    # セッション状態（会話履歴・clarification記録）
    conversation_history: list = []
    asked_clarifications: set = set()

    # 初回質問があれば先に処理
    if args.question:
        try:
            answer, conversation_history = run_once(
                args.question,
                mode=args.mode,
                max_iterations=args.max_iterations,
                flow=args.flow,
                user_agent=user_agent,
                conversation_history=conversation_history,
                asked_clarifications=asked_clarifications,
            )
            user_agent.show_message("\n" + answer + "\n")
        except Exception as e:
            user_agent.show_message(f"ERROR: {e}")

    # 対話モード（常駐チャットボット、Ctrl+Cで終了）
    print("Lab Multi-Agent Chatbot started. Type 'exit' or Ctrl+C to quit.")
    print("-" * 50)
    try:
        while True:
            q = user_agent.get_question()
            if not q:
                continue
            if q.lower() in {"exit", "quit"}:
                break
            if q.lower() == "clear":
                conversation_history = []
                asked_clarifications = set()
                user_agent.show_message("[Session cleared]")
                continue
            try:
                answer, conversation_history = run_once(
                    q,
                    mode=args.mode,
                    max_iterations=args.max_iterations,
                    flow=args.flow,
                    user_agent=user_agent,
                    conversation_history=conversation_history,
                    asked_clarifications=asked_clarifications,
                )
                user_agent.show_message("\n" + answer + "\n")
            except KeyboardInterrupt:
                raise
            except Exception as e:
                # 初心者向けに、落ちた理由をそのまま表示
                user_agent.show_message(f"ERROR: {e}")
                user_agent.show_message("Hint: check your .env (see .env.example).")
    except KeyboardInterrupt:
        print("\nBye!")


if __name__ == "__main__":
    main()
