from __future__ import annotations

from typing import Annotated, List

from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

from .common import make_system_prompt
from ..knowledge import PrivateKnowledgeResult, search_private_knowledge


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
    @tool
    def private_knowledge_tool(
        query: Annotated[str, "Search query about lab internal knowledge"],
    ) -> str:
        """Search internal lab knowledge base and return sources + context."""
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
        "あなたはプライベート知見エージェントです。\n"
        "- private_knowledge_tool のみを使って内部情報を取得する。\n"
        "- 必ず private_knowledge_tool を最低1回呼び出してから回答する。\n"
        "- ユーザ質問に meta:tag=meeting 等が含まれる場合は、会議/議事録に該当する文書を優先して抽出する。\n"
        "- 要約は日付・議題・決定事項・アクションの順に整理する。\n"
        "- 出力は関連する内部事実・制約の簡潔な箇条書き。\n"
        "- 不確実な点があれば短い『Open Questions』を必ず付ける。"
    )

    return create_react_agent(llm, tools=tools, prompt=prompt)
