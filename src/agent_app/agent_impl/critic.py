from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langgraph.prebuilt import create_react_agent

from .common import make_system_prompt
from .private import build_tools_for_private_agent


def build_critic_agent(*, llm: ChatGoogleGenerativeAI):
    prompt = make_system_prompt(
        "あなたは批評エージェントです。\n"
        "- 目的: 回答の品質改善。\n"
        "- 論理の曖昧さ/前提の抜け/実験設計の弱点を指摘。\n"
        "- 出力: 具体的な改善点と確認すべき質問の箇条書き。\n"
        "- 新しい事実は追加しない。構造・論理のみ批評する。"
    )
    return create_react_agent(llm, tools=[], prompt=prompt)


def build_verifier_agent(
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
    tavily_api_key: str,
):
    private_tools = build_tools_for_private_agent(
        docs_dir=docs_dir,
        enable_rag=enable_rag,
        chroma_dir=chroma_dir,
        google_api_key=google_api_key,
        embedding_model=embedding_model,
        notion_api_key=notion_api_key,
        notion_database_id=notion_database_id,
        notion_page_ids=notion_page_ids,
    )
    tavily_tool = TavilySearch(max_results=5, api_key=tavily_api_key)

    prompt = make_system_prompt(
        "あなたは検証エージェント（ハルシネーション検出）です。\n"
        "- private_knowledge_tool と TavilySearch を使って主張を検証してよい。\n"
        "- ANSWER を根拠に照らして確認し、新しい事実は作らない。\n"
        "- 根拠不足なら unsupported とし、必要な検索クエリを提案する。\n"
        "- 出力はJSONのみ。keys: verdict, unsupported_claims, supported_claims, "
        "needs_followup, suggested_private_queries, suggested_web_queries, notes.\n"
        "- verdict: 重大な問題がなければ 'pass'、問題があれば 'needs_fix'。"
    )

    return create_react_agent(llm, tools=private_tools + [tavily_tool], prompt=prompt)
