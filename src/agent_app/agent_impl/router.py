from __future__ import annotations

from typing import Literal, TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI

from .common import _extract_json_object


class RouteDecision(TypedDict):
    route: Literal["search", "analysis"]
    confidence: float
    reason: str


def build_router(*, llm: ChatGoogleGenerativeAI):
    def route(question: str) -> RouteDecision:
        prompt = (
            "あなたは研究支援システムのルーターです。\n"
            "ユーザ要求が (A) 迅速な検索/要約 か (B) 深い分析 のどちらかを判断。\n\n"
            "返答は JSON のみ。keys: route, confidence, reason。\n"
            "- route は 'search' か 'analysis'。\n"
            "ヒューリスティクス:\n"
            "- 批評/反復改善/厳密検証/多段分析を求める -> analysis\n"
            "- 参照収集/簡潔な要約/基本説明 -> search\n"
            "- 迷ったら analysis（信頼度低め）。\n\n"
            f"USER_QUESTION:\n{question}"
        )

        resp = llm.invoke(prompt)
        try:
            data = _extract_json_object(resp.content)
        except Exception:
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
