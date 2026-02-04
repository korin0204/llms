from __future__ import annotations

import json

from langchain_google_genai import ChatGoogleGenerativeAI

from .common import _extract_json_object
from .fact_check import FactCheckReport


def build_judge(*, llm: ChatGoogleGenerativeAI):
    """回答品質が十分かを判定するエージェント（終了条件）。"""

    def judge(*, draft: str, critic: str, fact_report: FactCheckReport, iteration: int, max_iterations: int) -> dict:
        if fact_report.get("unsupported_claims") and iteration < max_iterations:
            return {
                "done": False,
                "reason": "Unsupported claims remain; revise to remove or mark as 要確認.",
            }

        prompt = (
            "あなたは研究支援回答の厳格な品質判定者です。\n"
            "現在のドラフトがユーザに出せる品質か判断してください。\n\n"
            "返答はJSONのみ。keys: done, reason。\n"
            "- done: 一貫性・実用性があり、重大な根拠不足がない場合に true。\n"
            "- iteration が max_iterations に近い場合は終了を優先。\n\n"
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
            if iteration >= max_iterations:
                return {"done": True, "reason": "judge parse failed; max_iterations reached"}
            if not str(draft or "").strip():
                return {"done": False, "reason": "judge parse failed; draft is empty"}
            return {"done": True, "reason": "judge parse failed; no unsupported claims"}

    return judge
