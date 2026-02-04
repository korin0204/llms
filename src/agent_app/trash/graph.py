"""LangGraphのワークフロー定義。

要件（ユーザ希望）:
- ユーザ質問から「検索中心」か「分析中心」かをrouterする
- 検索中心: 1回で完遂するフロー
- 分析中心: 反復して、批評家エージェント・ハルシネーションチェック等で品質を上げ、
  十分よい回答になったら出力する

このファイルは「グラフの配線（ノード間の遷移）」だけを担当します。
各エージェントそのものの定義は agents.py にあります。
"""

from __future__ import annotations

from typing import Literal, TypedDict

import json

import os

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from .agents import FactCheckReport, RouteDecision
from .knowledge import search_private_knowledge


def _content_to_text(content) -> str:
  """LangChain message content をプレーンテキストへ正規化する。

  Gemini等で content が list になるケースを吸収します。
  """

  if isinstance(content, str):
    return content
  if isinstance(content, list):
    parts: list[str] = []
    for item in content:
      if isinstance(item, str):
        parts.append(item)
      elif isinstance(item, dict):
        t = item.get("text") or item.get("content")
        if isinstance(t, str):
          parts.append(t)
        else:
          parts.append(json.dumps(item, ensure_ascii=False))
      else:
        parts.append(str(item))
    return "\n".join(parts)
  return str(content)


def _supervisor_is_semantically_new(
  *,
  supervisor_llm,
  previous: str,
  current: str,
) -> bool:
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
    from .agents import _extract_json_object

    resp = supervisor_llm.invoke(instruction)
    data = _extract_json_object(resp.content)
    return bool(data.get("is_new"))
  except Exception:
    return prev != curr


def _supervisor_needs_web(query: str) -> bool:
  q = (query or "").lower()
  return any(k in q for k in ["最新", "recent", "news", "web", "公開", "論文", "publication", "202"])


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


def _supervisor_worker_signature(state: "AgentState", worker: str) -> str:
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


class AgentState(TypedDict):
  """グラフ全体で共有する状態。

  messages:
    LangGraph/LangChainの標準的な会話履歴。

  private_summary / web_summary:
    それぞれのエージェントが集めた証拠（要約）。

  route:
    - "auto"    : routerに判断させる
    - "search"  : 検索中心（ワンショット）
    - "analysis": 分析中心（反復改善）
  """

  messages: list[BaseMessage]
  private_summary: str
  web_summary: str

  route: Literal["auto", "search", "analysis"]
  route_decision: RouteDecision | None

  draft: str
  critic: str
  fact_report: FactCheckReport | None
  iteration: int
  max_iterations: int
  pending_web_queries: list[str]

  final_answer: str

  # meta augmentation (first step)
  meta_decision: dict | None
  stop_early: bool

  # supervisor flow
  next: str
  supervisor_steps: int
  supervisor_max_steps: int
  supervisor_check: dict | None
  last_private_summary: str
  last_web_summary: str
  no_new_info_workers: list[str]
  worker_last_input: dict[str, str]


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
    return (
      "INVALID_ARGUMENT" in msg
      and "Function calling is not enabled" in msg
    )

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
    """最初にユーザ質問へ meta: を付与する（必要なら差し戻し）。"""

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

    # none
    reason = state["meta_decision"].get("reason", "") if isinstance(state["meta_decision"], dict) else ""
    state["messages"].append(HumanMessage(content=f"[meta] none reason={reason}", name="meta_agent"))
    return state

  def private_node(state: AgentState) -> AgentState:
    """ユーザ質問からプライベート知見を抽出するノード。"""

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
    """外部検索で補完するノード（Tavily）。"""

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
    """ファクトチェックで不足した根拠を補うため、追加の外部検索を走らせる。"""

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
    """検索中心フローの最終回答ノード。"""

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
    """ユーザ質問を search / analysis に分岐する。"""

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
        content=f"[router] route={decision['route']} conf={decision['confidence']:.2f} reason={decision['reason']}",
        name="router",
      )
    )
    return state

  def draft_node(state: AgentState) -> AgentState:
    """分析フローの初期ドラフト（advisorをドラフターとして使う）。"""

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
    """ドラフトを批評する。"""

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
    """根拠（内部/外部要約）とドラフトの整合性を確認する。"""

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
    state["messages"].append(
      HumanMessage(content=f"[fact_check] {report}", name="fact_checker")
    )
    return state

  def revise_node(state: AgentState) -> AgentState:
    """批評・ファクトチェックを反映して改稿する。"""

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
    """終了条件を判定し、必要ならfinal_answerを確定する。"""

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
    """最終回答をmessagesに明示的に残す。"""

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

  def judge_node(state: AgentState) -> AgentState:
    """終了条件を判定し、必要ならfinal_answerを確定する。"""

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
    """最終回答をmessagesに明示的に残す。"""

    final_answer = state.get("final_answer") or state.get("draft") or ""

    # 念のため、unsupported_claims が残っている場合は末尾に『要確認』を付ける。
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

  def _route_after_router(state: AgentState) -> str:
    return "search_private" if state.get("route") == "search" else "analysis_private"

  def _analysis_next_after_fact_check(state: AgentState) -> str:
    return "web_verify" if (state.get("pending_web_queries") or []) else "revise"

  def _analysis_continue_or_end(state: AgentState) -> str:
    return "finalize" if state.get("final_answer") else "critic"

  workflow = StateGraph(AgentState)

  workflow.add_node("meta", meta_node)

  workflow.add_node("router", route_node)

  # Search flow
  workflow.add_node("search_private", private_node)
  workflow.add_node("search_web", web_node)
  workflow.add_node("search_advisor", advisor_node)

  # Analysis flow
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

  def _after_meta(state: AgentState) -> str:
    return END if state.get("stop_early") else "router"

  workflow.add_conditional_edges("meta", _after_meta)

  workflow.add_conditional_edges("router", _route_after_router)

  # One-shot search
  workflow.add_edge("search_private", "search_web")
  workflow.add_edge("search_web", "search_advisor")
  workflow.add_edge("search_advisor", END)

  # Iterative analysis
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


# Refactor shim: prefer split modules for new imports
from .graph_state import AgentState as AgentState
from .graph_router import build_graph as build_graph
from .graph_supervisor import build_supervisor_graph as build_supervisor_graph

__all__ = ["AgentState", "build_graph", "build_supervisor_graph"]


def build_supervisor_graph(
  *,
  meta_augmenter,
  supervisor_llm,
  private_agent,
  web_agent,
  advisor_agent,
  critic_agent,
  max_steps: int = 6,
):
  """Supervisor型（監督者）フロー。

  - Supervisor が次に呼ぶ worker（private/web/advisor）を選択
  - worker は必ず supervisor に戻って報告
  - FINISH で終了（最終回答は advisor が作る）

  重要:
  - Gemini の tool calling 非対応でも動くよう、Supervisor は JSON のみでルーティングする
    （function calling を使わない）
  """

  # NOTE: build_graph との重複はあるが、既存実装を壊さずに新フローを追加するため
  # まずは局所的に定義する。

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
    return (
      "INVALID_ARGUMENT" in msg
      and "Function calling is not enabled" in msg
    )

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
    """最終回答の妥当性を検証する（private/web にアクセス可能）。"""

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
        from .agents import _extract_json_object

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
    # ループ制限
    steps = int(state.get("supervisor_steps", 0))
    state["supervisor_steps"] = steps + 1
    state["supervisor_max_steps"] = int(state.get("supervisor_max_steps", max_steps))
    if state["supervisor_steps"] > int(state["supervisor_max_steps"]):
      state["next"] = "advisor"
      state["messages"].append(HumanMessage(content="[supervisor] max steps reached -> advisor", name="supervisor"))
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
    check = state.get("supervisor_check") if isinstance(state.get("supervisor_check"), dict) else {}
    unsupported = check.get("unsupported_claims") if isinstance(check, dict) else None
    needs_followup = bool(check.get("needs_followup")) if isinstance(check, dict) else False
    has_issues = bool(unsupported) or needs_followup or (check.get("verdict") == "needs_fix")
    check_present = bool(check)
    # 毎回渡されるプロンプト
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
      from .agents import _extract_json_object

      resp = supervisor_llm.invoke(instruction)
      obj = _extract_json_object(resp.content)
      nxt = str(obj.get("next") or "").strip().lower()
      reason = str(obj.get("reason") or "")[:300]
    except Exception:
      # フォールバックのヒューリスティクス
      nxt = "private" if not private_ok else "advisor"
      if "最新" in q or "recent" in q.lower() or "202" in q or "web" in q.lower():
        nxt = "web" if not web_ok else "advisor"
      reason = "fallback heuristic"

    if nxt not in {"private", "web", "critic", "advisor", "finish"}:
      nxt = "advisor"

    current_signature = _supervisor_worker_signature(state, nxt)
    if worker_last_input.get(nxt) == current_signature:
      if nxt in {"private", "web"}:
        nxt = "advisor"
      elif nxt == "advisor":
        nxt = "finish" if have_answer else "advisor"
      elif nxt == "critic":
        nxt = "finish" if have_answer else "advisor"

    if nxt in {"private", "web"} and nxt in no_new_workers:
      nxt = "critic" if have_answer else "advisor"

    if simple_request and not have_answer:
      if private_ok or web_ok:
        nxt = "advisor"
      else:
        nxt = "web" if needs_web else "private"

    if simple_request and have_answer and nxt == "critic" and not verify_request:
      nxt = "finish"

    # finish は final_answer がある時だけ
    if nxt == "finish" and not have_answer:
      nxt = "advisor"
    if nxt == "finish" and have_answer and not check_present and not (simple_request and not verify_request):
      nxt = "critic"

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
