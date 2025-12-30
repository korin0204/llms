"""設定読み込み。

このファイルは「実装を簡略化しつつ事故りにくく」するために、
環境変数(.env)から設定を読み込みます。

- APIキーはコードにハードコードしない
- ない場合は起動時にわかりやすいエラーを出す

（LLM初心者向け）
環境変数は OS / シェル / 実行環境からPythonに渡される値で、
秘密情報を安全に管理する一般的な手段です。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """アプリ設定。

    できるだけ「何を変えれば挙動が変わるか」を明確にするため、
    すべての設定をここに集約します。
    """

    google_api_key: str
    tavily_api_key: str

    gemini_model_private: str
    gemini_model_public: str

    # Embeddings (for RAG)
    gemini_embedding_model: str

    private_docs_dir: str

    # Notion (optional)
    notion_api_key: str | None
    notion_database_id: str | None
    notion_page_ids: list[str]

    enable_rag: bool
    chroma_dir: str

    # Meta augmentation agent (optional, first step)
    enable_meta_agent: bool
    meta_agent_prompt_extra: str
    meta_agent_assume_latest: bool
    meta_agent_default_recency_days: int


def _require_env(name: str) -> str:
    """必須環境変数を取得し、なければわかりやすいエラーにする。"""

    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Missing required environment variable: {name}. "
            f"Create a .env file (see .env.example) or export it in your shell."
        )
    return value


def load_settings(*, require_tavily: bool = True) -> Settings:
    """.env を読み込んで Settings を返す。"""

    # .env があれば読み込む（なければ何もしない）
    load_dotenv(override=False)

    google_api_key = _require_env("GOOGLE_API_KEY")
    tavily_api_key = _require_env("TAVILY_API_KEY") if require_tavily else os.environ.get("TAVILY_API_KEY", "")

    gemini_model_private = os.environ.get("GEMINI_MODEL_PRIVATE", "gemini-1.5-pro")
    gemini_model_public = os.environ.get("GEMINI_MODEL_PUBLIC", "gemini-1.5-pro")
    gemini_embedding_model = os.environ.get("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004")

    private_docs_dir = os.environ.get("PRIVATE_DOCS_DIR", "private_docs")

    notion_api_key = os.environ.get("NOTION_API_KEY")
    notion_database_id = os.environ.get("NOTION_DATABASE_ID")
    notion_page_ids_raw = os.environ.get("NOTION_PAGE_IDS", "").strip()
    notion_page_ids = [p.strip() for p in notion_page_ids_raw.split(",") if p.strip()]

    enable_rag = os.environ.get("ENABLE_RAG", "0") == "1"
    chroma_dir = os.environ.get("CHROMA_DIR", ".chroma")

    enable_meta_agent = os.environ.get("ENABLE_META_AGENT", "1") == "1"
    meta_agent_prompt_extra = os.environ.get("META_AGENT_SYSTEM_EXTRA", "").strip()
    meta_agent_assume_latest = os.environ.get("META_AGENT_ASSUME_LATEST", "1") == "1"
    try:
        meta_agent_default_recency_days = int(os.environ.get("META_AGENT_DEFAULT_RECENCY_DAYS", "365"))
    except Exception:
        meta_agent_default_recency_days = 365

    return Settings(
        google_api_key=google_api_key,
        tavily_api_key=tavily_api_key,
        gemini_model_private=gemini_model_private,
        gemini_model_public=gemini_model_public,
        gemini_embedding_model=gemini_embedding_model,
        private_docs_dir=private_docs_dir,

        notion_api_key=notion_api_key,
        notion_database_id=notion_database_id,
        notion_page_ids=notion_page_ids,
        enable_rag=enable_rag,
        chroma_dir=chroma_dir,

        enable_meta_agent=enable_meta_agent,
        meta_agent_prompt_extra=meta_agent_prompt_extra,
        meta_agent_assume_latest=meta_agent_assume_latest,
        meta_agent_default_recency_days=max(1, int(meta_agent_default_recency_days)),
    )
