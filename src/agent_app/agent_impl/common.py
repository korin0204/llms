from __future__ import annotations

import json
import re

from langchain_google_genai import ChatGoogleGenerativeAI


def _content_to_text(content) -> str:
    """LangChain message content をプレーンテキストへ落とす。"""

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


def _extract_json_object(text: str) -> dict:
    """LLM出力から最初のJSONオブジェクトを雑に抽出する。"""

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

    if s.startswith("{") and s.endswith("}"):
        try:
            return json.loads(s)
        except Exception:
            pass

    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", s, flags=re.IGNORECASE):
        candidate = m.group(1).strip()
        obj = _find_balanced_object(candidate)
        if not obj:
            continue
        try:
            return json.loads(obj)
        except Exception:
            continue

    obj = _find_balanced_object(s)
    if obj:
        return json.loads(obj)

    raise ValueError("No JSON object found in model output")


def build_private_llm(*, google_api_key: str, model: str) -> ChatGoogleGenerativeAI:
    """プライベート情報を扱うLLM（Gemini）を作る。"""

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
    """各エージェントのSystem Promptの雛形。"""

    return (
        "You are a careful research assistant working in a multi-agent system. "
        "Follow the role instructions strictly. "
        "If information is missing, state assumptions and propose what to check next.\n\n"
        f"ROLE:\n{role_description}"
    )
