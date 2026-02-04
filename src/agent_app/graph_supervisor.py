from __future__ import annotations

import calendar
import json
import os
import re
from datetime import datetime, timezone

from langchain_tavily import TavilySearch

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from .agent_impl.common import _content_to_text, _extract_json_object
from .graph_state import AgentState
from .knowledge import search_private_knowledge


def _supervisor_is_semantically_new(*, supervisor_llm, previous: str, current: str) -> bool:
    prev = (previous or "").strip()
    curr = (current or "").strip()
    if not curr:
        return False
    if not prev:
        return True
    if prev == curr:
        return False

    instruction = (
        "あなたは意味的な重複判定器です。\n"
        "PREVIOUS と CURRENT を比較し、CURRENT に新規情報があるか判断してください。\n"
        "返答はJSONのみ: {\"is_new\": true|false, \"reason\": \"short\"}。\n"
        "意味的に同じなら is_new=false。\n\n"
        f"PREVIOUS:\n{prev}\n\n"
        f"CURRENT:\n{curr}\n"
    )

    try:
        resp = supervisor_llm.invoke(instruction)
        data = _extract_json_object(resp.content)
        return bool(data.get("is_new"))
    except Exception:
        return prev != curr


def _supervisor_needs_web(query: str) -> bool:
    q = (query or "").lower()
    return any(
        k in q
        for k in [
            "最新",
            "recent",
            "news",
            "web",
            "公開",
            "論文",
            "publication",
            "202",
            "天気",
            "weather",
            "気温",
            "降水",
        ]
    )


def _supervisor_needs_verification(query: str) -> bool:
    q = (query or "").lower()
    return any(k in q for k in ["検証", "確認", "根拠", "出典", "真偽", "裏付け", "fact", "verify", "evidence"])


def _supervisor_is_simple_request(query: str) -> bool:
    q = (query or "").strip()
    if not q:
        return True
    if len(q) > 60:
        return False
    complex_markers = [
        "詳しく",
        "詳細",
        "深く",
        "分析",
        "比較",
        "批判",
        "批評",
        "精査",
        "検証",
        "網羅",
        "設計",
        "理由",
        "なぜ",
        "review",
        "rigor",
        "推論",
        "proof",
        "数式",
    ]
    return not any(k in q for k in complex_markers)


def _supervisor_worker_signature(state: AgentState, worker: str) -> str:
    q = str(state["messages"][0].content) if state.get("messages") else ""
    private_summary = state.get("private_summary") or ""
    web_summary = state.get("web_summary") or ""
    final_answer = state.get("final_answer") or ""
    check = state.get("supervisor_check") or ""
    if worker == "private":
        return f"q={q}"
    if worker == "web":
        return f"q={q}|private={private_summary}"
    if worker == "advisor":
        return f"q={q}|private={private_summary}|web={web_summary}"
    if worker == "critic":
        return f"q={q}|final={final_answer}|check={check}"
    return f"q={q}|private={private_summary}|web={web_summary}|final={final_answer}"


def _supervisor_is_meeting_query(query: str) -> bool:
    q = (query or "").lower()
    return (
        "meta:tag=meeting" in q
        or "meta:tags=meeting" in q
        or "ミーティング" in q
        or "meeting" in q
    )


def _infer_year_month(query: str) -> tuple[int | None, int | None]:
    if not query:
        return None, None
    q = str(query)
    m = re.search(r"(\d{4})\s*年\s*(\d{1,2})\s*月", q)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"(\d{4})[/-](\d{1,2})", q)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"(\d{1,2})\s*月", q)
    if m:
        return None, int(m.group(1))
    return None, None


def _meeting_meta_tokens(query: str) -> dict[str, list[str]]:
    year, month = _infer_year_month(query)
    filters: dict[str, list[str]] = {"tags": ["meeting"]}
    if month:
        if year is None:
            year = datetime.now(timezone.utc).year
        last_day = calendar.monthrange(year, month)[1]
        filters["after"] = [f"{year:04d}-{month:02d}-01"]
        filters["before"] = [f"{year:04d}-{month:02d}-{last_day:02d}"]
    return filters


def build_supervisor_graph(
    *,
    meta_augmenter,
    supervisor_llm,
    private_agent,
    web_agent,
    advisor_agent,
    critic_agent,
    max_steps: int = 3,
):
    """Supervisor型（監督者）フロー。"""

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

        if _supervisor_is_meeting_query(question):
            filters = _meeting_meta_tokens(question)
            token_str = _format_meta_tokens(filters)
            if token_str:
                new_q = (question.strip() + " " + token_str).strip()
                state["messages"][0] = HumanMessage(content=new_q)
            state["meta_decision"] = {
                "action": "add",
                "filters": filters,
                "reason": "meeting query -> add meeting tag and optional date range",
            }
            state["messages"].append(
                HumanMessage(content=f"[meta] added: {token_str} reason=meeting query", name="meta_agent")
            )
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
            worker_signature = _supervisor_worker_signature(state, "private")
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

        last = (state.get("last_private_summary") or "").strip()
        now = (private_summary or "").strip()
        no_new = bool(now) and not _supervisor_is_semantically_new(
            supervisor_llm=supervisor_llm,
            previous=last,
            current=now,
        )
        state["last_private_summary"] = private_summary
        no_new_workers = list(state.get("no_new_info_workers") or [])
        if no_new:
            if "private" not in no_new_workers:
                no_new_workers.append("private")
        else:
            no_new_workers = [w for w in no_new_workers if w != "private"]
        state["no_new_info_workers"] = no_new_workers
        worker_last_input = dict(state.get("worker_last_input") or {})
        worker_last_input["private"] = worker_signature
        state["worker_last_input"] = worker_last_input
        return state

    def web_node(state: AgentState) -> AgentState:
        try:
            worker_signature = _supervisor_worker_signature(state, "web")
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

        def _tavily_fallback_summary(query: str) -> str:
            api_key = os.environ.get("TAVILY_API_KEY", "").strip()
            if not api_key:
                return new_web_summary
            tool = TavilySearch(max_results=5, api_key=api_key)
            try:
                raw = tool.invoke({"query": query})
            except Exception:
                try:
                    raw = tool.invoke(query)
                except Exception:
                    return new_web_summary

            results = []
            if isinstance(raw, dict):
                results = raw.get("results") or []
            elif isinstance(raw, list):
                results = raw

            if not results:
                return "見つかりませんでした。"

            lines: list[str] = []
            for r in results[:3]:
                if not isinstance(r, dict):
                    continue
                title = r.get("title") or r.get("url") or "(no title)"
                url = r.get("url") or ""
                content = (r.get("content") or "").strip().replace("\n", " ")
                snippet = content[:160] + ("..." if len(content) > 160 else "")
                lines.append(f"- {title}\n  - {url}\n  - {snippet}")

            return "\n".join(lines) if lines else "見つかりませんでした。"

        if not new_web_summary.strip() or "見つかりません" in new_web_summary:
            q = str(state["messages"][0].content) if state.get("messages") else ""
            new_web_summary = _tavily_fallback_summary(q)

        _dbg("web.summary", new_web_summary, color="32")
        if state.get("web_summary"):
            web_summary = state["web_summary"] + "\n\n---\n\n" + new_web_summary
        else:
            web_summary = new_web_summary
        state["messages"].append(HumanMessage(content=new_web_summary, name="web_agent"))
        state["web_summary"] = web_summary

        last = (state.get("last_web_summary") or "").strip()
        now = (new_web_summary or "").strip()
        no_new = bool(now) and not _supervisor_is_semantically_new(
            supervisor_llm=supervisor_llm,
            previous=last,
            current=now,
        )
        state["last_web_summary"] = new_web_summary
        no_new_workers = list(state.get("no_new_info_workers") or [])
        if no_new:
            if "web" not in no_new_workers:
                no_new_workers.append("web")
        else:
            no_new_workers = [w for w in no_new_workers if w != "web"]
        state["no_new_info_workers"] = no_new_workers
        worker_last_input = dict(state.get("worker_last_input") or {})
        worker_last_input["web"] = worker_signature
        state["worker_last_input"] = worker_last_input
        return state

    def advisor_node(state: AgentState) -> AgentState:
        try:
            worker_signature = _supervisor_worker_signature(state, "advisor")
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
        worker_last_input = dict(state.get("worker_last_input") or {})
        worker_last_input["advisor"] = worker_signature
        state["worker_last_input"] = worker_last_input
        return state

    def critic_node(state: AgentState) -> AgentState:
        answer = (state.get("final_answer") or "").strip()
        if not answer:
            state["messages"].append(HumanMessage(content="[critic] no answer to verify", name="critic"))
            return state

        q = str(state["messages"][0].content) if state.get("messages") else ""
        payload = (
            "ANSWER にハルシネーションや根拠不足がないか検証してください。\n"
            "必要なら内部文書・Webをツールで二重確認する。\n"
            "返答はJSONのみ。\n\n"
            f"USER_QUESTION:\n{q}\n\n"
            f"ANSWER:\n{answer}"
        )

        try:
            worker_signature = _supervisor_worker_signature(state, "critic")
            result = critic_agent.invoke({"messages": [HumanMessage(content=payload)]})
            raw = _content_to_text(result["messages"][-1].content)
            try:
                report = _extract_json_object(raw)
            except Exception:
                report = {"verdict": "needs_fix", "notes": "failed to parse verifier output", "raw": raw}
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

        state["supervisor_check"] = report
        state["critic"] = raw
        state["messages"].append(HumanMessage(content=f"[verify] {raw}", name="critic"))
        try:
            _dbg("supervisor.verify", json.dumps(report, ensure_ascii=False, indent=2), color="31")
        except Exception:
            _dbg("supervisor.verify", str(report), color="31")
        worker_last_input = dict(state.get("worker_last_input") or {})
        worker_last_input["critic"] = worker_signature
        state["worker_last_input"] = worker_last_input
        return state

    def supervisor_node(state: AgentState) -> AgentState:
        steps = int(state.get("supervisor_steps", 0))
        state["supervisor_steps"] = steps + 1
        state["supervisor_max_steps"] = int(state.get("supervisor_max_steps", max_steps))
        if state["supervisor_steps"] > int(state["supervisor_max_steps"]):
            state["next"] = "finish"
            state["messages"].append(HumanMessage(content="[supervisor] max steps reached -> finish", name="supervisor"))
            return state

        q = str(state["messages"][0].content) if state.get("messages") else ""
        private_ok = bool((state.get("private_summary") or "").strip())
        web_ok = bool((state.get("web_summary") or "").strip())
        have_answer = bool((state.get("final_answer") or "").strip())
        no_new_workers = set(state.get("no_new_info_workers") or [])
        worker_last_input = dict(state.get("worker_last_input") or {})
        simple_request = _supervisor_is_simple_request(q)
        needs_web = _supervisor_needs_web(q)
        verify_request = _supervisor_needs_verification(q)
        meeting_query = _supervisor_is_meeting_query(q)
        check = state.get("supervisor_check") if isinstance(state.get("supervisor_check"), dict) else {}
        unsupported = check.get("unsupported_claims") if isinstance(check, dict) else None
        needs_followup = bool(check.get("needs_followup")) if isinstance(check, dict) else False
        has_issues = bool(unsupported) or needs_followup or (check.get("verdict") == "needs_fix")
        check_present = bool(check)

        instruction = (
            "あなたはマルチエージェントのSUPERVISORです。\n"
            "不足している情報に基づいて次のworkerを選んでください。\n"
            "Workers:\n"
            "- private: 内部文書検索 (RAG/private)\n"
            "- web: Web検索 (Tavily)\n"
            "- critic: 回答の検証（private+web）\n"
            "- advisor: 統合して最終回答を書く\n"
            "Rules:\n"
            "- 返答はJSONのみ。\n"
            "- next は private, web, critic, advisor, finish のいずれか。\n"
            "- 内部情報が必要なら private を優先。\n"
            "- 最新/公開情報が必要なら web。\n"
            "- meta:tag=meeting や会議/議事録の要約要求では web を避け、private を優先。\n"
            "- private_summary が更新されたら advisor を再実行して反映する。\n"
            "- 十分な根拠が揃ったら advisor。\n"
            "- advisor の後に critic で検証。\n"
            "- unresolved がない最終回答があれば finish。\n"
            "- 以前に新情報なしだったworkerは避ける。\n"
            "- 短文で簡易な質問は、最小のやり取りで完了（最大1回の検索→advisor→finish）。\n"
            "- 難しい思考/精査タスクは、必要に応じて private/web/critic を増やす。\n"
            "JSON schema: {\"next\":\"private|web|critic|advisor|finish\", \"reason\":\"short\"}\n"
            "\n"
            f"STATE:\n- private_summary_present: {private_ok}\n- web_summary_present: {web_ok}\n- final_answer_present: {have_answer}\n- critic_report_present: {check_present}\n- critic_has_issues: {has_issues}\n- no_new_info_workers: {sorted(no_new_workers)}\n- simple_request: {simple_request}\n- needs_web: {needs_web}\n- verify_request: {verify_request}\n"
            f"USER_QUESTION:\n{q}\n"
        )

        try:
            resp = supervisor_llm.invoke(instruction)
            obj = _extract_json_object(resp.content)
            nxt = str(obj.get("next") or "").strip().lower()
            reason = str(obj.get("reason") or "")[:300]
        except Exception:
            nxt = "private" if not private_ok else "advisor"
            if "最新" in q or "recent" in q.lower() or "202" in q or "web" in q.lower():
                nxt = "web" if not web_ok else "advisor"
            reason = "fallback heuristic"

        if nxt not in {"private", "web", "critic", "advisor", "finish"}:
            nxt = "advisor"

        advisor_signature = _supervisor_worker_signature(state, "advisor")
        advisor_fresh = worker_last_input.get("advisor") == advisor_signature

        # criticが問題を指摘した場合は修正フローへ
        if has_issues and check_present:
            suggested_web = check.get("suggested_web_queries") if isinstance(check, dict) else None
            suggested_private = check.get("suggested_private_queries") if isinstance(check, dict) else None
            if suggested_web and "web" not in no_new_workers:
                nxt = "web"
                reason = "critic detected issues -> re-search web"
            elif suggested_private and "private" not in no_new_workers:
                nxt = "private"
                reason = "critic detected issues -> re-search private"
            else:
                nxt = "advisor"
                reason = "critic detected issues -> advisor to revise"
        # 簡易質問かつ回答があり、advisorが最新でcriticに問題なしなら即finish
        elif simple_request and have_answer and advisor_fresh and not verify_request and not has_issues:
            nxt = "finish"
            reason = "simple request with fresh answer -> finish"
        elif (private_ok or web_ok) and not advisor_fresh:
            # 証拠があるがadvisorが古い → advisor再実行
            nxt = "advisor"
            reason = "advisor must refresh after evidence"
        else:
            # meeting/メタタグ対応
            if meeting_query and nxt == "web":
                nxt = "private" if not private_ok else "advisor"
                reason = "meeting/meta tag -> prefer private/advisor"
            if meeting_query and not private_ok:
                nxt = "private"
                reason = "meeting/meta tag -> private first"

            # 同一署名の繰り返し回避
            current_signature = _supervisor_worker_signature(state, nxt)
            if worker_last_input.get(nxt) == current_signature:
                if nxt in {"private", "web"}:
                    nxt = "advisor" if not advisor_fresh else "finish"
                elif nxt == "advisor":
                    nxt = "finish" if have_answer else "advisor"
                elif nxt == "critic":
                    nxt = "finish" if have_answer else "advisor"

            # 新情報なしworker回避
            if nxt in {"private", "web"} and nxt in no_new_workers:
                nxt = "critic" if have_answer else "advisor"

            # 簡易質問で証拠なし→最初の検索へ
            if simple_request and not have_answer:
                if private_ok or web_ok:
                    nxt = "advisor"
                else:
                    nxt = "web" if needs_web else "private"

            # finishへのガード
            if nxt == "finish" and not have_answer:
                nxt = "advisor"
            if nxt == "finish" and have_answer and not check_present and not (simple_request and not verify_request):
                nxt = "critic"
            # criticが問題を指摘している場合はfinishしない
            if nxt == "finish" and has_issues:
                nxt = "advisor"
                reason = "critic has issues -> advisor to revise"

        state["next"] = nxt
        state["messages"].append(HumanMessage(content=f"[supervisor] next={nxt} reason={reason}", name="supervisor"))
        try:
            _dbg("supervisor.decision", json.dumps({"next": nxt, "reason": reason}, ensure_ascii=False, indent=2), color="34")
        except Exception:
            _dbg("supervisor.decision", f"next={nxt} reason={reason}", color="34")
        return state

    def finalize_node(state: AgentState) -> AgentState:
        final_answer = (state.get("final_answer") or "").strip()
        if not final_answer:
            final_answer = "(No answer generated.)"
        state["messages"].append(HumanMessage(content=final_answer, name="final"))
        state["final_answer"] = final_answer
        _dbg("final", final_answer, color="92")
        return state

    def _after_meta(state: AgentState) -> str:
        return END if state.get("stop_early") else "supervisor"

    def _route_after_supervisor(state: AgentState) -> str:
        nxt = str(state.get("next") or "").strip().lower()
        if nxt == "private":
            return "private"
        if nxt == "web":
            return "web"
        if nxt == "critic":
            return "critic"
        if nxt == "advisor":
            return "advisor"
        return "finalize"

    def _back_or_end(state: AgentState) -> str:
        return END if state.get("stop_early") else "supervisor"

    workflow = StateGraph(AgentState)
    workflow.add_node("meta", meta_node)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("private", private_node)
    workflow.add_node("web", web_node)
    workflow.add_node("advisor", advisor_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("finalize", finalize_node)

    workflow.add_edge(START, "meta")
    workflow.add_conditional_edges("meta", _after_meta)

    workflow.add_conditional_edges("supervisor", _route_after_supervisor)
    workflow.add_conditional_edges("private", _back_or_end)
    workflow.add_conditional_edges("web", _back_or_end)
    workflow.add_conditional_edges("critic", _back_or_end)
    workflow.add_conditional_edges("advisor", _back_or_end)
    workflow.add_edge("finalize", END)

    return workflow.compile()
