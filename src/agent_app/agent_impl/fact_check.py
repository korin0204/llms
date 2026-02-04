from __future__ import annotations

from typing import TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI

from .common import _extract_json_object


class FactCheckReport(TypedDict):
    unsupported_claims: list[str]
    needs_more_web: bool
    suggested_web_queries: list[str]


def build_fact_checker(*, llm: ChatGoogleGenerativeAI):
    def check(*, evidence: str, draft: str) -> FactCheckReport:
        prompt = (
            "あなたはハルシネーション/根拠不足チェック担当です。\n"
            "EVIDENCE と DRAFT を見比べ、EVIDENCEで支持できない主張を特定してください。\n"
            "外部知識は使わない。\n\n"
            "返答はJSONのみ。keys: unsupported_claims, needs_more_web, suggested_web_queries。\n"
            "- unsupported_claims: 問題の主張を短く引用/言い換えたリスト\n"
            "- needs_more_web: 外部検証が必要なら true\n"
            "- suggested_web_queries: 必要な検索クエリ\n\n"
            f"EVIDENCE:\n{evidence}\n\n"
            f"DRAFT:\n{draft}"
        )
        resp = llm.invoke(prompt)
        try:
            data = _extract_json_object(resp.content)
        except Exception:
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

        queries = [str(q)[:200] for q in queries if str(q).strip()][:5]

        return {
            "unsupported_claims": [str(c)[:300] for c in unsupported][:10],
            "needs_more_web": needs_more_web,
            "suggested_web_queries": queries,
        }

    return check
