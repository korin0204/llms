from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from .common import _extract_json_object, make_system_prompt


class MetaAugmentDecision(TypedDict, total=False):
    action: Literal["none", "add", "ask"]
    filters: dict[str, list[str]]
    reason: str
    confidence: float
    question_to_user: str


def _load_known_private_metadata_values(private_docs_dir: str) -> dict[str, list[str]]:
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
    known = _load_known_private_metadata_values(private_docs_dir)

    today = datetime.now(timezone.utc).date().isoformat()
    default_after = (datetime.now(timezone.utc) - timedelta(days=max(1, int(default_recency_days)))).date().isoformat()

    system = make_system_prompt(
        "あなたはメタフィルタエージェント（ルーティング/検索の前段）です。\n"
        "目的: ユーザ質問に private RAG 用の meta フィルタを付与するか判断します。\n"
        "ルール:\n"
        "- 既に 'meta:' トークンがある場合は action='none'。\n"
        "- 天気/ニュース/最新情報/公開情報など、明らかに外部Web検索が必要な質問は即座に action='none'。\n"
        "- 研究室内部の情報（プロジェクト/議事録/運営等）に関する質問のみ filters を検討。\n"
        "- 自信があるときだけ filters を追加。曖昧で内部情報の可能性がある場合のみ確認質問 (action='ask')。\n"
        "- 文脈汚染を避けるため、audience/project/期間の混在を避ける。\n"
        "- 返答は JSON のみ（説明文なし）。日本語で出力すること。\n"
        "\n"
        "出力JSONスキーマ:\n"
        "{\n"
        "  \"action\": \"none\"|\"add\"|\"ask\",\n"
        "  \"filters\": {\"project\":[...],\"audience\":[...],\"tags\":[...],\"after\":[...],\"before\":[...]},\n"
        "  \"confidence\": 0.0-1.0,\n"
        "  \"reason\": \"短い理由（日本語）\",\n"
        "  \"question_to_user\": \"（action=askの場合のみ、日本語で質問）\"\n"
        "}\n"
        "\n"
        f"Today (UTC): {today}\n"
        f"latest を推奨する場合は after={default_after}（直近 {default_recency_days} 日）を使ってよい。\n"
        f"Assume-most-users-want-latest: {assume_latest}\n"
        "既知候補（必要時のみ利用・新規発明は避ける）:\n"
        f"- project: {known.get('project', [])}\n"
        f"- audience: {known.get('audience', [])}\n"
        f"- tags: {known.get('tags', [])}\n"
        + ("\n" + prompt_extra.strip() if prompt_extra and prompt_extra.strip() else "")
    )

    # 外部情報が必要なキーワード（天気/ニュース等）
    external_keywords = [
        "天気", "weather", "気温", "降水", "予報",
        "ニュース", "news", "最新", "recent",
        "株価", "為替", "スポーツ", "選挙",
    ]

    def decide(question: str) -> MetaAugmentDecision:
        if not question:
            return {"action": "none", "filters": {}, "confidence": 0.0, "reason": "empty question"}

        if "meta:" in question:
            return {"action": "none", "filters": {}, "confidence": 1.0, "reason": "explicit meta provided"}

        # 外部情報が必要な質問はclarificationなしで即座にnone
        q_lower = question.lower()
        if any(kw in q_lower for kw in external_keywords):
            return {"action": "none", "filters": {}, "confidence": 1.0, "reason": "外部情報が必要な質問"}

        payload = (
            "ユーザ質問:\n" + question.strip() + "\n\n"
            "曖昧さと文脈汚染リスクを踏まえて action を決めてください。"
        )

        msg = llm.invoke([HumanMessage(content=system), HumanMessage(content=payload)])
        raw = msg.content
        try:
            obj = _extract_json_object(raw)
        except Exception:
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
