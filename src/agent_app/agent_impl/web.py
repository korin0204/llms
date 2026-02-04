from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langgraph.prebuilt import create_react_agent

from .common import make_system_prompt


def build_web_agent(*, llm: ChatGoogleGenerativeAI, tavily_api_key: str):
    tavily_tool = TavilySearch(max_results=5, api_key=tavily_api_key)

    prompt = make_system_prompt(
        "あなたはWeb調査エージェントです。\n"
        "- TavilySearch のみを使って公開情報を取得する。\n"
        "- 必ず TavilySearch を最低1回呼び出す。\n"
        "- ユーザ質問のキーワードをそのまま検索クエリに含める。\n"
        "- 結果が少ない場合は、短い同義語で1回だけ検索し直す（例: 『今日 岐阜 天気』）。\n"
        "- 取得結果はURL付きで1〜3件の箇条書き要約にする。\n"
        "- 見つからない場合は見つからないと明示する。"
    )

    return create_react_agent(llm, tools=[tavily_tool], prompt=prompt)
