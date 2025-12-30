"""LangGraphで使う各エージェントの定義。

このサンプルでは3役に分けます:

1) Private Agent
   - 研究室内のプライベート文書から関連情報を取り出す
   - LLMは簡略化のため Gemini API を使用（要望に合わせる）

2) Web Agent
   - Tavilyで外部検索し、要点をまとめる

3) Advisor Agent
   - Private Agent / Web Agent の結果を統合し、研究助言を作成

（LLM初心者向け）
- 役割分担するメリットは「プロンプトが短くなる」「責務が明確になる」ことです。
- それぞれが得意なツールだけを持つことで、誤用を減らせます。
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, List, Literal, TypedDict

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langgraph.prebuilt import create_react_agent

from .knowledge import PrivateKnowledgeResult, search_private_knowledge


class MetaAugmentDecision(TypedDict, total=False):
        """質問文に meta: を付与するかどうかの判定結果。

        action:
            - "none": 何もしない
            - "add" : metaフィルタを追加
            - "ask" : ユーザに意図/期間などを確認して差し戻す

        filters:
            追加するメタ（例: {"project": ["connectome"], "tags": ["pipeline"], "after": ["2025-01-01"]}）

        question_to_user:
            action=="ask" のときに返す確認質問
        """

        action: Literal["none", "add", "ask"]
        filters: dict[str, list[str]]
        reason: str
        confidence: float
        question_to_user: str


def _load_known_private_metadata_values(private_docs_dir: str) -> dict[str, list[str]]:
    """private_docs/metadata.json から既知の候補（tags/project/audience）を集める。

    LLMが勝手に変な値を作りにくくするためのヒント。
    """

    base = Path(private_docs_dir)
    index_path = base / "metadata.json"
    if not index_path.exists():
        return {"tags": [], "project": [], "audience": []}

    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        return {"tags": [], "project": [], "audience": []}

    files = {}
    defaults = {}
    if isinstance(data, dict):
        defaults = data.get("defaults") if isinstance(data.get("defaults"), dict) else {}
        files = data.get("files") if isinstance(data.get("files"), dict) else {}

    tags: set[str] = set()
    projects: set[str] = set()
    audiences: set[str] = set()

    def ingest(meta: dict):
        if not isinstance(meta, dict):
            return
        p = meta.get("project")
        if isinstance(p, str) and p.strip():
            projects.add(p.strip())
        a = meta.get("audience")
        if isinstance(a, str) and a.strip():
            audiences.add(a.strip())
        t = meta.get("tags") or meta.get("tag")
        if isinstance(t, list):
            for x in t:
                if isinstance(x, str) and x.strip():
                    tags.add(x.strip())
        elif isinstance(t, str) and t.strip():
            for x in t.split(","):
                if x.strip():
                    tags.add(x.strip())

    ingest(defaults)
    for _, meta in files.items():
        ingest(meta)

    return {
        "tags": sorted(tags),
        "project": sorted(projects),
        "audience": sorted(audiences),
    }


def build_meta_augmenter(
    *,
    llm: ChatGoogleGenerativeAI,
    private_docs_dir: str,
    prompt_extra: str = "",
    assume_latest: bool = True,
    default_recency_days: int = 365,
):
    """質問文に meta: フィルタを自動付与する“最初のエージェント”を作る。

    期待する振る舞い:
    - 既に meta: が書かれているなら no-op
    - 曖昧ならユーザへ差し戻し（質問）
    - 自信があるときだけ meta: を付与
    """

    known = _load_known_private_metadata_values(private_docs_dir)

    today = datetime.now(timezone.utc).date().isoformat()
    default_after = (datetime.now(timezone.utc) - timedelta(days=max(1, int(default_recency_days)))).date().isoformat()

    system = make_system_prompt(
        "You are the META FILTER agent (first step before routing/search).\n"
        "Your job: decide whether to add meta filters to the user's question for private RAG retrieval.\n"
        "Rules:\n"
        "- If the user already provided any 'meta:' tokens, return action='none'.\n"
        "- Only add filters when you are confident; otherwise ask 1-2 clarifying questions (action='ask').\n"
        "- Prefer reducing context contamination: avoid mixing different audiences/projects/time ranges.\n"
        "- Output JSON ONLY (no prose).\n"
        "\n"
        "Output JSON schema:\n"
        "{\n"
        "  \"action\": \"none\"|\"add\"|\"ask\",\n"
        "  \"filters\": {\"project\":[...],\"audience\":[...],\"tags\":[...],\"after\":[...],\"before\":[...]},\n"
        "  \"confidence\": 0.0-1.0,\n"
        "  \"reason\": \"short\",\n"
        "  \"question_to_user\": \"(only if action=ask)\"\n"
        "}\n"
        "\n"
        f"Today (UTC): {today}\n"
        f"If you decide to default to 'latest', you MAY use after={default_after} (last {default_recency_days} days).\n"
        f"Assume-most-users-want-latest: {assume_latest}\n"
        "Known candidates (use them when appropriate; don't invent new ones unless necessary):\n"
        f"- project: {known.get('project', [])}\n"
        f"- audience: {known.get('audience', [])}\n"
        f"- tags: {known.get('tags', [])}\n"
        + ("\n" + prompt_extra.strip() if prompt_extra and prompt_extra.strip() else "")
    )

    def decide(question: str) -> MetaAugmentDecision:
        if not question:
            return {"action": "none", "filters": {}, "confidence": 0.0, "reason": "empty question"}

        if "meta:" in question:
            return {"action": "none", "filters": {}, "confidence": 1.0, "reason": "explicit meta provided"}

        payload = (
            "User question:\n" + question.strip() + "\n\n"
            "Decide action based on ambiguity and risk of context contamination."
        )

        msg = llm.invoke([HumanMessage(content=system), HumanMessage(content=payload)])
        raw = msg.content
        try:
            obj = _extract_json_object(raw)
        except Exception:
            # 失敗したら安全側（何もしない）
            return {
                "action": "none",
                "filters": {},
                "confidence": 0.0,
                "reason": "failed to parse meta agent output",
            }

        action = obj.get("action")
        if action not in {"none", "add", "ask"}:
            action = "none"

        filters_in = obj.get("filters") if isinstance(obj.get("filters"), dict) else {}
        filters: dict[str, list[str]] = {}
        for k, v in filters_in.items():
            if not isinstance(k, str):
                continue
            key = k.strip().lower()
            if key not in {"project", "audience", "tags", "tag", "after", "before"}:
                continue
            if isinstance(v, str):
                vals = [x.strip() for x in v.split(",") if x.strip()]
            elif isinstance(v, list):
                vals = [str(x).strip() for x in v if str(x).strip()]
            else:
                vals = []
            if not vals:
                continue
            # tag は tags に正規化
            if key == "tag":
                key = "tags"
            filters.setdefault(key, []).extend(vals)

        out: MetaAugmentDecision = {
            "action": action,
            "filters": filters,
            "confidence": float(obj.get("confidence") or 0.0),
            "reason": str(obj.get("reason") or ""),
        }
        if action == "ask":
            out["question_to_user"] = str(obj.get("question_to_user") or "どの範囲の情報が必要ですか？")
        return out

    return decide


class RouteDecision(TypedDict):
        """Routerの判定結果。

        route:
            - "search"  : 調査・検索中心（ワンショットで完遂）
            - "analysis": 深い分析（批評/検証/改稿を反復して品質を上げる）

        confidence:
            0〜1の自信度（目安）。
        reason:
            どうしてそのルートかの短い理由。
        """

        route: Literal["search", "analysis"]
        confidence: float
        reason: str


class FactCheckReport(TypedDict):
        """ハルシネーション/根拠不足チェック結果。

        unsupported_claims:
            根拠（内部/外部要約）から支持できない主張のリスト。
        needs_more_web:
            追加で外部検索が必要かどうか。
        suggested_web_queries:
            追加検索するなら、その具体クエリ。
        """

        unsupported_claims: list[str]
        needs_more_web: bool
        suggested_web_queries: list[str]


def _extract_json_object(text: str) -> dict:
    """LLM出力から最初のJSONオブジェクトを雑に抽出する。

    LLMは余計な前置きやコードフェンスを返すことがあるので、
    ここで頑健にパースします。
    """

    # Geminiなど一部プロバイダでは content が「パーツの配列」になることがある。
    # その場合もJSON抽出できるように、まず文字列へ正規化する。
    if not isinstance(text, str):
        text = _content_to_text(text)

    s = text.strip()

    def _find_balanced_object(t: str) -> str | None:
        start = t.find("{")
        if start == -1:
            return None

        depth = 0
        in_string = False
        escape = False
        for i in range(start, len(t)):
            ch = t[i]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return t[start : i + 1]
        return None

    # 1) まず全体がJSONっぽければそのまま読む
    if s.startswith("{") and s.endswith("}"):
        try:
            return json.loads(s)
        except Exception:
            pass

    # 2) ```json ...``` の中身を優先
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", s, flags=re.IGNORECASE):
        candidate = m.group(1).strip()
        obj = _find_balanced_object(candidate)
        if not obj:
            continue
        try:
            return json.loads(obj)
        except Exception:
            continue

    # 3) フェンス外も含めて最初のバランスした {...} を探す
    obj = _find_balanced_object(s)
    if obj:
        return json.loads(obj)

    raise ValueError("No JSON object found in model output")


def _content_to_text(content) -> str:
    """LangChain message content をプレーンテキストへ落とす。

    - str の場合はそのまま
    - list の場合は、よくある {"type": "text", "text": "..."} 形式を連結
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


def build_private_llm(*, google_api_key: str, model: str) -> ChatGoogleGenerativeAI:
    """プライベート情報を扱うLLM（Gemini）を作る。"""

    # temperatureは、まずは低め＝安定した出力に寄せる
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=0.2,
        google_api_key=google_api_key,
    )


def build_public_llm(*, google_api_key: str, model: str) -> ChatGoogleGenerativeAI:
    """外部検索の要約・統合に使うLLM（ここもGeminiで統一）。"""

    return ChatGoogleGenerativeAI(
        model=model,
        temperature=0.2,
        google_api_key=google_api_key,
    )


def make_system_prompt(role_description: str) -> str:
    """各エージェントのSystem Promptの雛形。

    「このエージェントは何をしてよい/してはいけないか」を明確にするのが重要です。
    """

    return (
        "You are a careful research assistant working in a multi-agent system. "
        "Follow the role instructions strictly. "
        "If information is missing, state assumptions and propose what to check next.\n\n"
        f"ROLE:\n{role_description}"
    )


def build_tools_for_private_agent(
    *,
    docs_dir: str,
    enable_rag: bool,
    chroma_dir: str,
    google_api_key: str,
    embedding_model: str,
    notion_api_key: str | None,
    notion_database_id: str | None,
    notion_page_ids: list[str],
) -> List:
    """Private Agentが使うツールを定義。"""

    @tool
    def private_knowledge_tool(
        query: Annotated[str, "Search query about lab internal knowledge"],
    ) -> str:
        """研究室内のプライベート文書から関連部分を取得する。

        返す文字列はLLMの入力にそのまま混ざるので、
        - できるだけ出典を含める
        - 長すぎないようにする
        を意識します。
        """

        result: PrivateKnowledgeResult = search_private_knowledge(
            query=query,
            docs_dir=docs_dir,
            enable_rag=enable_rag,
            chroma_dir=chroma_dir,
            google_api_key=google_api_key,
            embedding_model=embedding_model,
            notion_api_key=notion_api_key,
            notion_database_id=notion_database_id,
            notion_page_ids=notion_page_ids,
        )

        sources = "\n".join(f"- {s}" for s in result.sources) if result.sources else "(none)"
        return (
            f"MODE: {result.mode}\n"
            f"SOURCES:\n{sources}\n\n"
            f"CONTEXT:\n{result.context}"
        )

    return [private_knowledge_tool]


def build_private_agent(
    *,
    llm: ChatGoogleGenerativeAI,
    docs_dir: str,
    enable_rag: bool,
    chroma_dir: str,
    google_api_key: str,
    embedding_model: str,
    notion_api_key: str | None,
    notion_database_id: str | None,
    notion_page_ids: list[str],
):
    """Private Agent (ReAct) を作成。"""

    tools = build_tools_for_private_agent(
        docs_dir=docs_dir,
        enable_rag=enable_rag,
        chroma_dir=chroma_dir,
        google_api_key=google_api_key,
        embedding_model=embedding_model,
        notion_api_key=notion_api_key,
        notion_database_id=notion_database_id,
        notion_page_ids=notion_page_ids,
    )

    prompt = make_system_prompt(
        "You are the PRIVATE KNOWLEDGE agent.\n"
        "- You may ONLY use the private_knowledge_tool to gather internal context.\n"
        "- Your output must be a concise bullet summary of relevant internal facts and constraints.\n"
        "- Always include a short 'Open Questions' section if anything is uncertain."
    )

    return create_react_agent(llm, tools=tools, prompt=prompt)


def build_web_agent(*, llm: ChatGoogleGenerativeAI, tavily_api_key: str):
    """Web Agent (ReAct) を作成。"""

    tavily_tool = TavilySearch(max_results=5, api_key=tavily_api_key)

    prompt = make_system_prompt(
        "You are the WEB RESEARCH agent.\n"
        "- You may ONLY use TavilySearch to gather public information.\n"
        "- Summarize findings with sources (URLs).\n"
        "- Avoid hallucination: if you couldn't find it, say so."
    )

    return create_react_agent(llm, tools=[tavily_tool], prompt=prompt)


def build_advisor_agent(*, llm: ChatGoogleGenerativeAI):
    """Advisor Agent（統合役）。

    このエージェントはツールを持ちません。
    代わりに、Private/Webエージェントが作った要約を材料に最終回答を作ります。
    """

    prompt = make_system_prompt(
        "You are the ADVISOR agent.\n"
        "- You will receive internal summary (from PRIVATE agent) and external summary (from WEB agent).\n"
        "- Produce concrete research advice with: hypotheses, experiment plan, risks, and what to measure.\n"
        "- Clearly separate: (Internal knowledge) vs (External sources).\n"
        "- Keep it practical for a lab setting.\n"
        "- IMPORTANT: Do NOT invent paper titles, author names, or years.\n"
        "- If you reference an external claim, it must be grounded in the provided WEB summary (ideally with a URL).\n"
        "- If evidence is insufficient, label it as '要確認' and suggest what to search next."
    )

    return create_react_agent(llm, tools=[], prompt=prompt)


def build_router(*, llm: ChatGoogleGenerativeAI):
    """ユーザ質問を「検索」か「分析」へルーティングする。

    ここではLangGraphのノードとして使いやすいよう、
    いわゆる router function ではなく、単純なLLM呼び出し関数を返します。
    """

    def route(question: str) -> RouteDecision:
        prompt = (
            "You are a router for a research assistant system.\n"
            "Decide whether the user request is mainly (A) quick search/synthesis or (B) deep analysis.\n\n"
            "Return ONLY a JSON object with keys: route, confidence, reason.\n"
            "- route must be 'search' or 'analysis'.\n"
            "Heuristics:\n"
            "- If the user asks for critique, iterative refinement, rigorous checking, or multi-step analysis -> analysis\n"
            "- If the user asks for collecting references, quick summary, or basic explanation -> search\n"
            "- If unsure, choose analysis with lower confidence.\n\n"
            f"USER_QUESTION:\n{question}"
        )

        resp = llm.invoke(prompt)
        try:
            data = _extract_json_object(resp.content)
        except Exception:
            # モデルがJSON制約を破っても落とさない（安全側に倒す）
            return {
                "route": "analysis",
                "confidence": 0.0,
                "reason": "failed to parse router JSON; default to analysis",
            }
        route_value = data.get("route")
        if route_value not in {"search", "analysis"}:
            route_value = "analysis"

        try:
            conf = float(data.get("confidence", 0.5))
        except Exception:
            conf = 0.5

        return {
            "route": route_value,
            "confidence": max(0.0, min(1.0, conf)),
            "reason": str(data.get("reason", ""))[:500],
        }

    return route


def build_critic_agent(*, llm: ChatGoogleGenerativeAI):
    """ドラフト回答を批評して改善点を出すエージェント。"""

    prompt = make_system_prompt(
        "You are the CRITIC agent.\n"
        "- Your job is to improve answer quality.\n"
        "- Identify unclear reasoning, missing assumptions, and weak experimental design.\n"
        "- Output: bullet list of concrete improvements and questions to resolve.\n"
        "- Do NOT introduce new facts; only critique structure and logic."
    )
    return create_react_agent(llm, tools=[], prompt=prompt)


def build_fact_checker(*, llm: ChatGoogleGenerativeAI):
    """ハルシネーション/根拠不足を検出するエージェント。

    ポイント:
    - ここでは「新しい事実を調べない」。
    - 既にある EVIDENCE（内部要約/外部要約）に照らして、支持できるかだけ判定。
    - 足りないなら、追加Web検索クエリを提案。
    """

    def check(*, evidence: str, draft: str) -> FactCheckReport:
        prompt = (
            "You are a hallucination and evidence-checking assistant.\n"
            "Given EVIDENCE and a DRAFT answer, find claims that are not supported by EVIDENCE.\n"
            "Do NOT use outside knowledge.\n\n"
            "Return ONLY a JSON object with keys: unsupported_claims, needs_more_web, suggested_web_queries.\n"
            "- unsupported_claims: list of short strings quoting or paraphrasing the problematic claim.\n"
            "- needs_more_web: true if verifying requires external sources.\n"
            "- suggested_web_queries: list of queries to run if needs_more_web is true.\n\n"
            f"EVIDENCE:\n{evidence}\n\n"
            f"DRAFT:\n{draft}"
        )
        resp = llm.invoke(prompt)
        try:
            data = _extract_json_object(resp.content)
        except Exception:
            # 失敗したら「追加検証なし・unsupportedなし」で続行
            return {
                "unsupported_claims": [],
                "needs_more_web": False,
                "suggested_web_queries": [],
            }

        unsupported = data.get("unsupported_claims")
        if not isinstance(unsupported, list):
            unsupported = []

        needs_more_web = bool(data.get("needs_more_web", False))
        queries = data.get("suggested_web_queries")
        if not isinstance(queries, list):
            queries = []

        # 長すぎる/危険なクエリを抑制（最小のガード）
        queries = [str(q)[:200] for q in queries if str(q).strip()][:5]

        return {
            "unsupported_claims": [str(c)[:300] for c in unsupported][:10],
            "needs_more_web": needs_more_web,
            "suggested_web_queries": queries,
        }

    return check


def build_reviser_agent(*, llm: ChatGoogleGenerativeAI):
    """批評とファクトチェック結果を反映してドラフトを改稿するエージェント。"""

    prompt = make_system_prompt(
        "You are the REVISER agent.\n"
        "- You will receive: (1) original draft, (2) critic feedback, (3) fact-check report, (4) evidence summaries.\n"
        "- Revise the draft to address the issues.\n"
        "- Remove or qualify unsupported claims.\n"
        "- Do NOT introduce any new factual claims, paper titles, or numeric results that are not in EVIDENCE.\n"
        "- If something might be true but is not supported, move it to a '要確認' section with a suggested web query.\n"
        "- Keep the final answer practical and structured."
    )
    return create_react_agent(llm, tools=[], prompt=prompt)


def build_judge(*, llm: ChatGoogleGenerativeAI):
    """回答品質が十分かを判定するエージェント（終了条件）。"""

    def judge(*, draft: str, critic: str, fact_report: FactCheckReport, iteration: int, max_iterations: int) -> dict:
        # ルールベースの最低限ガード:
        # unsupported_claims が残っている限り、原則 done は false。
        # ただし max_iterations に達したら「要確認付きで出す」ため done 扱いにする。
        if fact_report.get("unsupported_claims") and iteration < max_iterations:
            return {
                "done": False,
                "reason": "Unsupported claims remain; revise to remove or mark as 要確認.",
            }

        prompt = (
            "You are a strict quality judge for a research assistant answer.\n"
            "Decide if the current draft is good enough to output to the user.\n\n"
            "Return ONLY JSON with keys: done, reason.\n"
            "- done: true if the answer is coherent, actionable, and has no major unsupported claims.\n"
            "- Prefer finishing if iteration is near max_iterations.\n\n"
            f"iteration: {iteration}\n"
            f"max_iterations: {max_iterations}\n\n"
            f"FACT_REPORT: {json.dumps(fact_report, ensure_ascii=False)}\n\n"
            f"CRITIC: {critic}\n\n"
            f"DRAFT: {draft}"
        )
        resp = llm.invoke(prompt)
        try:
            data = _extract_json_object(resp.content)
            return {
                "done": bool(data.get("done", False)),
                "reason": str(data.get("reason", ""))[:500],
            }
        except Exception:
            # JudgeがJSONを返さない場合でも落とさない。
            # unsupported_claims が空なら、反復回数の状況に応じて安全に終了/継続を決める。
            if iteration >= max_iterations:
                return {"done": True, "reason": "judge parse failed; max_iterations reached"}
            if not str(draft or "").strip():
                return {"done": False, "reason": "judge parse failed; draft is empty"}
            return {"done": True, "reason": "judge parse failed; no unsupported claims"}

    return judge
