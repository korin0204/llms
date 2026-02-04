from __future__ import annotations

import json
import os

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from .agent_impl.common import _content_to_text
from .graph_state import AgentState
from .knowledge import search_private_knowledge


def build_graph(
    *,
    meta_augmenter,
    router,
    private_agent,
    web_agent,
    advisor_agent,
    critic_agent,
    fact_checker,
    reviser_agent,
    judge,
):
    """LangGraphのStateGraphを組み立てる。"""

    def _debug_enabled() -> bool:
        return os.environ.get("DEBUG", "0") == "1" or os.environ.get("AGENT_DEBUG", "0") == "1"

    def _ansi(code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m"

    def _truncate(s: str, n: int = 900) -> str:
        s = s if isinstance(s, str) else str(s)
        s = s.strip("\n")
        if len(s) <= n:
            return s
        return s[:n] + "\n... (truncated)"

    def _dbg(tag: str, payload: str, *, color: str = "36") -> None:
        if not _debug_enabled():
            return
        print(_ansi(color, f"\n[DEBUG:{tag}]\n{_truncate(payload)}\n"), flush=True)

    def _is_quota_exhausted_error(e: Exception) -> bool:
        msg = str(e)
        return (
            "RESOURCE_EXHAUSTED" in msg
            or "Quota exceeded" in msg
            or ("429" in msg and "EXHAUST" in msg.upper())
        )

    def _is_model_not_found_error(e: Exception) -> bool:
        msg = str(e)
        return (
            "NOT_FOUND" in msg
            and ("models/" in msg or "model" in msg.lower())
            and ("not found" in msg.lower() or "not supported" in msg.lower())
        )

    def _is_tool_calling_unsupported_error(e: Exception) -> bool:
        msg = str(e)
        return "INVALID_ARGUMENT" in msg and "Function calling is not enabled" in msg

    def _model_hint() -> str:
        return (
            "Geminiのモデル名が無効/非対応のため実行できませんでした。\n"
            "対処: `.env` の `GEMINI_MODEL_PRIVATE` と `GEMINI_MODEL_PUBLIC` を有効なモデル名に変更してください。\n"
            "例: `gemini-1.5-flash` / `gemini-1.5-pro`（環境やAPIバージョンで利用可否は変わります）"
        )

    def _tool_calling_hint() -> str:
        return (
            "選択中のGeminiモデルが tool/function calling に対応していないため、ReActエージェントを実行できませんでした。\n"
            "対処: `.env` の `GEMINI_MODEL_PRIVATE` / `GEMINI_MODEL_PUBLIC` を tool calling 対応モデルに変更してください。\n"
            "（例: `gemini-1.5-flash` / `gemini-1.5-pro`。利用可否は環境で変わります）"
        )

    def _quota_hint() -> str:
        return (
            "Geminiのクォータ上限に達したため、LLM呼び出しを継続できませんでした。\n"
            "対処: (1) しばらく待つ/翌日に再実行、(2) .env の GEMINI_MODEL_PRIVATE/GEMINI_MODEL_PUBLIC を別モデルへ変更、"
            "(3) 課金/クォータ設定を確認、(4) ENABLE_RAG=0 で内部文書の文書モードに落とす。"
        )

    def _format_meta_tokens(filters: dict | None) -> str:
        parts: list[str] = []
        if not isinstance(filters, dict):
            return ""
        for k, values in filters.items():
            if not isinstance(k, str):
                continue
            key = k.strip().lower()
            if key == "tag":
                key = "tags"
            if key not in {"project", "audience", "tags", "after", "before"}:
                continue
            if isinstance(values, str):
                vals = [x.strip() for x in values.split(",") if x.strip()]
            elif isinstance(values, list):
                vals = [str(x).strip() for x in values if str(x).strip()]
            else:
                vals = []
            for v in vals:
                parts.append(f"meta:{key}={v}")
        return " ".join(parts).strip()

    def meta_node(state: AgentState) -> AgentState:
        state["stop_early"] = False
        state["meta_decision"] = None

        if not state.get("messages"):
            state["meta_decision"] = {"action": "none", "reason": "no messages"}
            return state

        question = str(state["messages"][0].content)
        if "meta:" in question:
            state["meta_decision"] = {"action": "none", "reason": "explicit meta provided"}
            _dbg("meta.decision", json.dumps(state["meta_decision"], ensure_ascii=False, indent=2), color="35")
            return state

        decision = meta_augmenter(question)
        state["meta_decision"] = decision if isinstance(decision, dict) else {"action": "none"}

        try:
            _dbg("meta.decision", json.dumps(state["meta_decision"], ensure_ascii=False, indent=2), color="35")
        except Exception:
            _dbg("meta.decision", str(state["meta_decision"]), color="35")

        action = state["meta_decision"].get("action") if isinstance(state["meta_decision"], dict) else "none"
        if action == "ask":
            q = state["meta_decision"].get("question_to_user") or "意図（対象/期間/プロジェクト）を教えてください。"
            q = str(q)
            state["final_answer"] = q
            state["stop_early"] = True
            state["messages"].append(HumanMessage(content=f"[meta] ask: {q}", name="meta_agent"))
            return state

        if action == "add":
            filters = state["meta_decision"].get("filters") if isinstance(state["meta_decision"], dict) else None
            token_str = _format_meta_tokens(filters)
            if token_str:
                new_q = (question.strip() + " " + token_str).strip()
                state["messages"][0] = HumanMessage(content=new_q)
                reason = state["meta_decision"].get("reason", "") if isinstance(state["meta_decision"], dict) else ""
                state["messages"].append(HumanMessage(content=f"[meta] added: {token_str} reason={reason}", name="meta_agent"))
            else:
                state["messages"].append(HumanMessage(content="[meta] add requested but no filters", name="meta_agent"))
            return state

        reason = state["meta_decision"].get("reason", "") if isinstance(state["meta_decision"], dict) else ""
        state["messages"].append(HumanMessage(content=f"[meta] none reason={reason}", name="meta_agent"))
        return state

    def private_node(state: AgentState) -> AgentState:
        try:
            result = private_agent.invoke({"messages": state["messages"]})
            private_summary = _content_to_text(result["messages"][-1].content)
        except Exception as e:
            if _is_quota_exhausted_error(e):
                q = str(state["messages"][0].content)
                pk = search_private_knowledge(
                    query=q,
                    docs_dir=os.environ.get("PRIVATE_DOCS_DIR", "private_docs"),
                    enable_rag=False,
                    chroma_dir=os.environ.get("CHROMA_DIR", ".chroma"),
                    google_api_key=os.environ.get("GOOGLE_API_KEY", ""),
                    embedding_model=os.environ.get("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004"),
                    notion_api_key=os.environ.get("NOTION_API_KEY"),
                    notion_database_id=os.environ.get("NOTION_DATABASE_ID"),
                    notion_page_ids=[p.strip() for p in os.environ.get("NOTION_PAGE_IDS", "").split(",") if p.strip()],
                    k=4,
                )
                msg = _quota_hint() + "\n\n---\n\n" + "（内部文書抜粋）\n" + pk.context
                state["final_answer"] = msg
                state["stop_early"] = True
                state["messages"].append(HumanMessage(content="[private] quota exhausted -> fallback", name="private_agent"))
                state["private_summary"] = pk.context
                return state
            if _is_tool_calling_unsupported_error(e):
                q = str(state["messages"][0].content)
                pk = search_private_knowledge(
                    query=q,
                    docs_dir=os.environ.get("PRIVATE_DOCS_DIR", "private_docs"),
                    enable_rag=False,
                    chroma_dir=os.environ.get("CHROMA_DIR", ".chroma"),
                    google_api_key=os.environ.get("GOOGLE_API_KEY", ""),
                    embedding_model=os.environ.get("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004"),
                    notion_api_key=os.environ.get("NOTION_API_KEY"),
                    notion_database_id=os.environ.get("NOTION_DATABASE_ID"),
                    notion_page_ids=[p.strip() for p in os.environ.get("NOTION_PAGE_IDS", "").split(",") if p.strip()],
                    k=4,
                )
                state["final_answer"] = _tool_calling_hint() + "\n\n---\n\n" + "（内部文書抜粋）\n" + pk.context
                state["stop_early"] = True
                state["private_summary"] = pk.context
                return state
            if _is_model_not_found_error(e):
                state["final_answer"] = _model_hint()
                state["stop_early"] = True
                return state
            raise

        _dbg("private.summary", private_summary, color="36")
        state["messages"].append(HumanMessage(content=private_summary, name="private_agent"))
        state["private_summary"] = private_summary
        return state

    def web_node(state: AgentState) -> AgentState:
        try:
            result = web_agent.invoke({"messages": state["messages"]})
            new_web_summary = _content_to_text(result["messages"][-1].content)
        except Exception as e:
            if _is_quota_exhausted_error(e):
                state["final_answer"] = _quota_hint()
                state["stop_early"] = True
                state["messages"].append(HumanMessage(content="[web] quota exhausted", name="web_agent"))
                return state
            if _is_tool_calling_unsupported_error(e):
                state["final_answer"] = _tool_calling_hint()
                state["stop_early"] = True
                return state
            if _is_model_not_found_error(e):
                state["final_answer"] = _model_hint()
                state["stop_early"] = True
                return state
            raise

        _dbg("web.summary", new_web_summary, color="32")

        if state.get("web_summary"):
            web_summary = state["web_summary"] + "\n\n---\n\n" + new_web_summary
        else:
            web_summary = new_web_summary

        state["messages"].append(HumanMessage(content=new_web_summary, name="web_agent"))
        state["web_summary"] = web_summary
        return state

    def web_verify_node(state: AgentState) -> AgentState:
        queries = state.get("pending_web_queries") or []
        if not queries:
            return state

        instruction = (
            "追加検証のため、以下のクエリをそれぞれ調べ、重要ポイントとURLをまとめてください。\n"
            + "\n".join(f"- {q}" for q in queries)
        )
        state["messages"].append(HumanMessage(content=instruction, name="fact_check_router"))
        state["pending_web_queries"] = []
        return web_node(state)

    def advisor_node(state: AgentState) -> AgentState:
        try:
            result = advisor_agent.invoke({"messages": state["messages"]})
            answer = _content_to_text(result["messages"][-1].content)
        except Exception as e:
            if _is_quota_exhausted_error(e):
                state["final_answer"] = _quota_hint()
                state["stop_early"] = True
                state["messages"].append(HumanMessage(content="[advisor] quota exhausted", name="advisor"))
                return state
            if _is_tool_calling_unsupported_error(e):
                state["final_answer"] = _tool_calling_hint()
                state["stop_early"] = True
                return state
            if _is_model_not_found_error(e):
                state["final_answer"] = _model_hint()
                state["stop_early"] = True
                return state
            raise

        _dbg("advisor.answer", answer, color="33")

        state["messages"].append(HumanMessage(content=answer, name="advisor"))
        state["final_answer"] = answer
        return state

    def route_node(state: AgentState) -> AgentState:
        if state.get("route") in {"search", "analysis"}:
            state["route_decision"] = {
                "route": state["route"],
                "confidence": 1.0,
                "reason": "forced by user/CLI",
            }
            _dbg("router.decision", json.dumps(state["route_decision"], ensure_ascii=False, indent=2), color="34")
            return state

        question = state["messages"][0].content
        decision = router(str(question))
        state["route_decision"] = decision
        state["route"] = decision["route"]

        try:
            _dbg("router.decision", json.dumps(decision, ensure_ascii=False, indent=2), color="34")
        except Exception:
            _dbg("router.decision", str(decision), color="34")

        state["messages"].append(
            HumanMessage(
                content=(
                    f"[router] route={decision['route']} conf={decision['confidence']:.2f} reason={decision['reason']}"
                ),
                name="router",
            )
        )
        return state

    def draft_node(state: AgentState) -> AgentState:
        try:
            result = advisor_agent.invoke({"messages": state["messages"]})
            draft = _content_to_text(result["messages"][-1].content)
        except Exception as e:
            if _is_quota_exhausted_error(e):
                state["final_answer"] = _quota_hint()
                state["stop_early"] = True
                state["messages"].append(HumanMessage(content="[draft] quota exhausted", name="draft"))
                return state
            if _is_tool_calling_unsupported_error(e):
                state["final_answer"] = _tool_calling_hint()
                state["stop_early"] = True
                return state
            if _is_model_not_found_error(e):
                state["final_answer"] = _model_hint()
                state["stop_early"] = True
                return state
            raise
        _dbg("draft", draft, color="33")
        state["draft"] = draft
        state["messages"].append(HumanMessage(content=draft, name="draft"))
        return state

    def critic_node(state: AgentState) -> AgentState:
        payload = (
            "以下のDRAFTを批評し、改善点を箇条書きで出してください。\n\n"
            f"DRAFT:\n{state.get('draft','')}"
        )
        try:
            result = critic_agent.invoke({"messages": [HumanMessage(content=payload)]})
            critic = _content_to_text(result["messages"][-1].content)
        except Exception as e:
            if _is_quota_exhausted_error(e):
                state["final_answer"] = _quota_hint()
                state["stop_early"] = True
                state["messages"].append(HumanMessage(content="[critic] quota exhausted", name="critic"))
                return state
            if _is_tool_calling_unsupported_error(e):
                state["final_answer"] = _tool_calling_hint()
                state["stop_early"] = True
                return state
            if _is_model_not_found_error(e):
                state["final_answer"] = _model_hint()
                state["stop_early"] = True
                return state
            raise
        _dbg("critic", critic, color="31")
        state["critic"] = critic
        state["messages"].append(HumanMessage(content=critic, name="critic"))
        return state

    def fact_check_node(state: AgentState) -> AgentState:
        evidence = (
            "INTERNAL_SUMMARY:\n"
            + (state.get("private_summary") or "(none)")
            + "\n\nEXTERNAL_SUMMARY:\n"
            + (state.get("web_summary") or "(none)")
        )
        report = fact_checker(evidence=evidence, draft=state.get("draft", ""))
        state["fact_report"] = report
        try:
            _dbg("fact_report", json.dumps(report, ensure_ascii=False, indent=2), color="37")
        except Exception:
            _dbg("fact_report", str(report), color="37")
        state["pending_web_queries"] = report.get("suggested_web_queries", []) if report.get("needs_more_web") else []
        state["messages"].append(HumanMessage(content=f"[fact_check] {report}", name="fact_checker"))
        return state

    def revise_node(state: AgentState) -> AgentState:
        evidence = (
            "INTERNAL_SUMMARY:\n"
            + (state.get("private_summary") or "(none)")
            + "\n\nEXTERNAL_SUMMARY:\n"
            + (state.get("web_summary") or "(none)")
        )
        payload = (
            "以下を踏まえてDRAFTを改稿してください。\n"
            "- FACT_REPORT の unsupported_claims に該当する主張は、必ず削除するか『要確認』として明示してください。\n"
            "- EVIDENCEにない論文名・年・数値・固有名詞を新しく作らないでください。\n"
            "- 追加の外部検証が必要なら、『要確認』に具体的な検索クエリも書いてください。\n\n"
            f"EVIDENCE:\n{evidence}\n\n"
            f"DRAFT:\n{state.get('draft','')}\n\n"
            f"CRITIC:\n{state.get('critic','')}\n\n"
            f"FACT_REPORT:\n{state.get('fact_report')}\n"
        )
        try:
            result = reviser_agent.invoke({"messages": [HumanMessage(content=payload)]})
            new_draft = _content_to_text(result["messages"][-1].content)
        except Exception as e:
            if _is_quota_exhausted_error(e):
                state["final_answer"] = _quota_hint()
                state["stop_early"] = True
                state["messages"].append(HumanMessage(content="[revise] quota exhausted", name="revise"))
                return state
            if _is_tool_calling_unsupported_error(e):
                state["final_answer"] = _tool_calling_hint()
                state["stop_early"] = True
                return state
            if _is_model_not_found_error(e):
                state["final_answer"] = _model_hint()
                state["stop_early"] = True
                return state
            raise

        _dbg("revise", new_draft, color="93")

        state["iteration"] = int(state.get("iteration", 0)) + 1
        state["draft"] = new_draft
        state["messages"].append(HumanMessage(content=new_draft, name="draft"))
        return state

    def judge_node(state: AgentState) -> AgentState:
        fact_report = state.get("fact_report") or {
            "unsupported_claims": [],
            "needs_more_web": False,
            "suggested_web_queries": [],
        }
        decision = judge(
            draft=state.get("draft", ""),
            critic=state.get("critic", ""),
            fact_report=fact_report,
            iteration=int(state.get("iteration", 0)),
            max_iterations=int(state.get("max_iterations", 3)),
        )

        try:
            _dbg("judge.decision", json.dumps(decision, ensure_ascii=False, indent=2), color="95")
        except Exception:
            _dbg("judge.decision", str(decision), color="95")

        state["messages"].append(
            HumanMessage(content=f"[judge] done={decision['done']} reason={decision['reason']}", name="judge")
        )

        if decision.get("done") or int(state.get("iteration", 0)) >= int(state.get("max_iterations", 3)):
            state["final_answer"] = state.get("draft", "")
        return state

    def finalize_node(state: AgentState) -> AgentState:
        final_answer = state.get("final_answer") or state.get("draft") or ""

        report = state.get("fact_report") or {}
        unsupported = report.get("unsupported_claims") if isinstance(report, dict) else None
        if isinstance(unsupported, list) and unsupported:
            block = "\n\n---\n\n## 要確認（根拠が不足/未検証）\n" + "\n".join(
                f"- {str(c)[:300]}" for c in unsupported[:10]
            )
            final_answer = (final_answer + block).strip()

        state["messages"].append(HumanMessage(content=final_answer, name="final"))
        state["final_answer"] = final_answer
        _dbg("final", final_answer, color="92")
        return state

    def _after_meta(state: AgentState) -> str:
        return END if state.get("stop_early") else "router"

    def _route_after_router(state: AgentState) -> str:
        return "search_private" if state.get("route") == "search" else "analysis_private"

    def _analysis_next_after_fact_check(state: AgentState) -> str:
        return "web_verify" if (state.get("pending_web_queries") or []) else "revise"

    def _analysis_continue_or_end(state: AgentState) -> str:
        return "finalize" if state.get("final_answer") else "critic"

    workflow = StateGraph(AgentState)

    workflow.add_node("meta", meta_node)
    workflow.add_node("router", route_node)

    workflow.add_node("search_private", private_node)
    workflow.add_node("search_web", web_node)
    workflow.add_node("search_advisor", advisor_node)

    workflow.add_node("analysis_private", private_node)
    workflow.add_node("analysis_web", web_node)
    workflow.add_node("draft", draft_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("fact_check", fact_check_node)
    workflow.add_node("web_verify", web_verify_node)
    workflow.add_node("revise", revise_node)
    workflow.add_node("judge", judge_node)
    workflow.add_node("finalize", finalize_node)

    workflow.add_edge(START, "meta")
    workflow.add_conditional_edges("meta", _after_meta)

    workflow.add_conditional_edges("router", _route_after_router)

    workflow.add_edge("search_private", "search_web")
    workflow.add_edge("search_web", "search_advisor")
    workflow.add_edge("search_advisor", END)

    workflow.add_edge("analysis_private", "analysis_web")
    workflow.add_edge("analysis_web", "draft")
    workflow.add_edge("draft", "critic")
    workflow.add_edge("critic", "fact_check")
    workflow.add_conditional_edges("fact_check", _analysis_next_after_fact_check)
    workflow.add_edge("web_verify", "revise")
    workflow.add_edge("revise", "judge")
    workflow.add_conditional_edges("judge", _analysis_continue_or_end)
    workflow.add_edge("finalize", END)

    return workflow.compile()
