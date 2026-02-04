from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

from .common import make_system_prompt


def build_reviser_agent(*, llm: ChatGoogleGenerativeAI):
    """批評とファクトチェック結果を反映してドラフトを改稿するエージェント。"""

    prompt = make_system_prompt(
        "あなたは改稿エージェントです。\n"
        "- 入力: (1)ドラフト (2)批評 (3)ファクトチェック結果 (4)根拠要約。\n"
        "- 問題点を反映してドラフトを改稿する。\n"
        "- 根拠のない主張は削除または限定表現にする。\n"
        "- EVIDENCEにない事実/論文名/数値は新規追加しない。\n"
        "- 根拠不足は『要確認』に移し、必要な検索クエリを添える。\n"
        "- 実務的で構造化された回答にする。"
    )
    return create_react_agent(llm, tools=[], prompt=prompt)
