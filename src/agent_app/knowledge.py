"""プライベート知見（ローカル文書）の読み込みと検索。

要件:
- 研究室内のプライベートな知見を扱う
- RAGを使うかどうかは未定

方針:
- デフォルトは「ドキュメントをそのまま参照」(RAGなし)
- `ENABLE_RAG=1` かつ RAG用依存がある場合のみ、ベクトル検索(RAG)を有効化

注意:
- ここで返すテキストは、そのままLLMに渡される可能性があります。
  プライベート情報の取り扱いには注意してください。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Tuple

from langchain_core.documents import Document


@dataclass(frozen=True)
class PrivateKnowledgeResult:
    """プライベート文書検索の結果をLLMに渡しやすい形でまとめたもの。"""

    mode: str  # "document" or "rag"
    context: str
    sources: List[str]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def _normalize_text_nfkc(text: str) -> str:
    """Notion由来テキストでよく起きる表記揺れを少しだけ抑える。"""

    # 例: 全角英数→半角、結合文字など
    return unicodedata.normalize("NFKC", text)


def _try_parse_iso_date(value: str) -> datetime | None:
    """YYYY-MM-DD や ISO8601 をできる範囲で datetime にする（失敗時None）。"""

    if not value or not isinstance(value, str):
        return None
    v = value.strip()
    if not v:
        return None
    # Notionの last_edited_time は '2025-12-30T...' 形式
    try:
        if v.endswith("Z"):
            dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        else:
            dt = datetime.fromisoformat(v)

        # timezoneの有無が混在すると比較で落ちるので、UTCのawareに正規化
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        pass
    try:
        return datetime.strptime(v, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _infer_date_from_filename(name: str) -> str | None:
    """ファイル名から YYYY-MM-DD / YYYY_MM_DD を拾う。"""

    m = re.search(r"(\d{4})[-_](\d{2})[-_](\d{2})", name)
    if not m:
        return None
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"


def _parse_simple_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """YAML風の frontmatter を最小実装で読む。

    形式:
    ---
    key: value
    tags: [a, b]
    audience: M1
    ---
    body...

    依存を増やさずに、検索フィルタ用途に最低限必要なものだけ対応する。
    """

    if not isinstance(text, str):
        return {}, text
    if not text.startswith("---\n"):
        return {}, text

    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text

    header = text[4:end]
    body = text[end + len("\n---\n") :]

    meta: dict[str, Any] = {}
    for line in header.splitlines():
        if not line.strip() or line.strip().startswith("#"):
            continue
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip()
        val = v.strip()
        if not key:
            continue

        # list: [a, b]
        if val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            items = [x.strip() for x in inner.split(",") if x.strip()]
            meta[key] = items
            continue
        # comma separated
        if key.lower() in {"tags", "tag", "keywords"} and "," in val:
            items = [x.strip() for x in val.split(",") if x.strip()]
            meta[key] = items
            continue

        meta[key] = val

    return meta, body


def _normalize_index_rel_path(p: str) -> str:
    if not p:
        return ""
    s = str(p).strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s.lstrip("/")


def _load_private_docs_metadata_index(base: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """private_docs のメタデータ管理ファイルを読み込む（JSONのみ）。

    推奨形式:
    {
      "version": 1,
      "defaults": {"audience": "lab"},
      "files": {
        "00_overview.md": {"title": "...", "project": "...", "tags": ["..."]},
        "subdir/note.txt": {"title": "..."}
      }
    }

    - `PRIVATE_DOCS_METADATA_FILE` があればそれを優先
    - それ以外は `metadata.json` / `index.json` を探索
    """

    env_path = os.environ.get("PRIVATE_DOCS_METADATA_FILE", "").strip()
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend([base / "metadata.json", base / "index.json"])

    index_path = next((p for p in candidates if p.exists() and p.is_file()), None)
    if not index_path:
        return {}, {}

    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        return {}, {}

    defaults: dict[str, Any] = {}
    files_map: dict[str, dict[str, Any]] = {}

    if isinstance(data, dict):
        if isinstance(data.get("defaults"), dict):
            defaults = data.get("defaults") or {}

        files = data.get("files")
        if isinstance(files, dict):
            for k, v in files.items():
                rel = _normalize_index_rel_path(k)
                if not rel or not isinstance(v, dict):
                    continue
                files_map[rel] = v
        elif isinstance(files, list):
            for item in files:
                if not isinstance(item, dict):
                    continue
                rel = _normalize_index_rel_path(item.get("path") or item.get("file") or "")
                meta = item.get("meta")
                if rel and isinstance(meta, dict):
                    files_map[rel] = meta
    elif isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            rel = _normalize_index_rel_path(item.get("path") or item.get("file") or "")
            meta = item.get("meta")
            if rel and isinstance(meta, dict):
                files_map[rel] = meta

    # 空っぽは返さない
    defaults = defaults if isinstance(defaults, dict) else {}
    return files_map, defaults


def _parse_meta_query(query: str) -> tuple[str, dict[str, list[str]]]:
    """クエリから meta: フィルタを抽出して、埋め込みに混ぜないようにする。

    例:
    - "... meta:audience=M1 meta:after=2025-01-01"
    - "... meta:project=connectome"
    """

    if not query:
        return query, {}
    tokens = query.split()
    kept: list[str] = []
    filters: dict[str, list[str]] = {}

    for t in tokens:
        if not t.startswith("meta:"):
            kept.append(t)
            continue
        kv = t[len("meta:") :]
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        k = k.strip().lower()
        v = v.strip()
        if not k or not v:
            continue
        # 例: meta:tags=a,b のような指定も許容
        values = [x.strip() for x in v.split(",") if x.strip()]
        if not values:
            continue
        filters.setdefault(k, []).extend(values)

    return " ".join(kept).strip(), filters


def _doc_time(doc: Document) -> datetime | None:
    md = doc.metadata or {}
    for key in ["date", "notion_last_edited_time", "file_mtime"]:
        v = md.get(key)
        if isinstance(v, str):
            dt = _try_parse_iso_date(v)
            if dt:
                return dt
    return None


def _metadata_value_contains(value: Any, expected: str) -> bool:
    if value is None:
        return False
    exp = str(expected).strip().lower()
    if not exp:
        return False
    if isinstance(value, list):
        return any(str(x).strip().lower() == exp for x in value)
    if isinstance(value, str) and "," in value:
        tokens = [t.strip().lower() for t in value.split(",") if t.strip()]
        return exp in tokens
    return str(value).strip().lower() == exp


def _doc_matches_filters(doc: Document, filters: dict[str, list[str]]) -> bool:
    if not filters:
        return True
    md = doc.metadata or {}

    # 時間範囲
    if "after" in filters or "before" in filters:
        dt = _doc_time(doc)
        if not dt:
            return False
        after_list = filters.get("after", [])
        before_list = filters.get("before", [])

        after_dt: datetime | None = None
        for v in after_list:
            parsed = _try_parse_iso_date(v)
            if parsed and (after_dt is None or parsed > after_dt):
                after_dt = parsed

        before_dt: datetime | None = None
        for v in before_list:
            parsed = _try_parse_iso_date(v)
            if parsed and (before_dt is None or parsed < before_dt):
                before_dt = parsed

        if after_dt and dt < after_dt:
            return False
        if before_dt and dt > before_dt:
            return False

    # 単純一致（audience/project/dataset/tags 等）
    for k, values in filters.items():
        if k in {"after", "before"}:
            continue
        # tags/tag の扱いを少し柔らかく
        if k in {"tag", "tags"}:
            val = md.get("tags") or md.get("tag") or md.get("Keywords") or md.get("keywords")
            # AND: 指定したタグは全部含まれていてほしい
            for v in values:
                if not _metadata_value_contains(val, v):
                    return False
            continue

        # AND: 同じキーが複数回出たら全部満たす
        for v in values:
            if not _metadata_value_contains(md.get(k), v):
                return False

    return True


def _rerank_and_dedupe(retrieved: list[Document], *, k: int) -> list[Document]:
    """親ドキュメント単位の重複を抑えつつ、時系列を少し優先する。

    - 同一 parent_id から大量に取れてしまうと文脈が偏るので上限をかける
    - date/last_edited_time/mtime があるものは新しい順を優先
    """

    per_parent_limit = 2
    grouped: dict[str, list[Document]] = {}
    for d in retrieved:
        pid = str((d.metadata or {}).get("parent_id") or _doc_parent_id(d))
        grouped.setdefault(pid, []).append(d)

    flattened: list[Document] = []
    for pid, docs in grouped.items():
        docs_sorted = sorted(
            docs,
            key=lambda x: _doc_time(x) or datetime(1970, 1, 1, tzinfo=timezone.utc),
            reverse=True,
        )
        flattened.extend(docs_sorted[:per_parent_limit])

    # 全体としても新しい順を少し優先
    flattened = sorted(
        flattened,
        key=lambda x: _doc_time(x) or datetime(1970, 1, 1, tzinfo=timezone.utc),
        reverse=True,
    )
    return flattened[:k]


def _load_text_files(docs_dir: str) -> List[Document]:
    """docs_dir 以下のプライベートファイルを読み込む。

    対応:
    - .md / .txt : UTF-8想定（失敗時はignore）
    - .tex      : 生のTeXをテキストとして読み込む（簡易）
    - .pdf      : pypdf で抽出（依存がない場合はスキップ）
    """

    base = Path(docs_dir)
    if not base.exists():
        return []

    index_files, index_defaults = _load_private_docs_metadata_index(base)
    enable_frontmatter = os.environ.get("ENABLE_PRIVATE_DOCS_FRONTMATTER", "0") == "1"

    documents: List[Document] = []
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue

        suffix = path.suffix.lower()
        if suffix not in {".md", ".txt", ".tex", ".pdf"}:
            continue

        rel = path.relative_to(base).as_posix()

        # index由来メタ（defaults → file）
        extracted_meta: dict[str, Any] = dict(index_defaults)
        file_meta = index_files.get(rel) or index_files.get(path.name)
        if isinstance(file_meta, dict):
            extracted_meta.update(file_meta)

        text = ""

        if suffix == ".pdf":
            # PDF抽出は依存(pypdf)が必要。
            # 失敗してもアプリ全体が落ちないようにスキップします。
            try:
                from pypdf import PdfReader

                reader = PdfReader(str(path))
                pages = []
                for i, page in enumerate(reader.pages):
                    try:
                        pages.append(f"\n\n[PAGE {i+1}]\n" + (page.extract_text() or ""))
                    except Exception:
                        continue
                text = "".join(pages).strip()
            except Exception:
                continue
        else:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                # 研究室内では文字コードが混ざることがあるので、最低限のフォールバック
                text = path.read_text(encoding="utf-8", errors="ignore")

            # 後方互換: frontmatter を使いたい場合のみ有効化
            if enable_frontmatter and suffix in {".md", ".txt"}:
                fm, text = _parse_simple_frontmatter(text)
                if fm:
                    extracted_meta.update(fm)

            # .tex は最低限のノイズ除去だけしておく（必要なら後で改善）
            if suffix == ".tex":
                text = _light_tex_cleanup(text)

        if not text.strip():
            continue

        # ファイル由来メタデータ
        inferred_date = _infer_date_from_filename(path.name)
        try:
            mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
        except Exception:
            mtime = None

        meta = dict(extracted_meta)
        if inferred_date and "date" not in meta:
            meta["date"] = inferred_date
        if mtime and "file_mtime" not in meta:
            meta["file_mtime"] = mtime

        title = str(meta.get("title") or path.stem)
        meta_lines = [f"title: {title}", f"relative_path: {rel}"]
        if meta.get("date"):
            meta_lines.append(f"date: {meta.get('date')}")
        if meta.get("audience"):
            meta_lines.append(f"audience: {meta.get('audience')}")
        if meta.get("project"):
            meta_lines.append(f"project: {meta.get('project')}")
        tags_val = meta.get("tags") or meta.get("tag")
        if isinstance(tags_val, list) and tags_val:
            meta_lines.append(f"tags: {', '.join(str(x) for x in tags_val)}")
        elif isinstance(tags_val, str) and tags_val.strip():
            meta_lines.append(f"tags: {tags_val.strip()}")
        if meta.get("file_mtime"):
            meta_lines.append(f"file_mtime: {meta.get('file_mtime')}")

        meta_block = "[FILE_METADATA]\n" + "\n".join(meta_lines)
        page_text = (meta_block + "\n\n" + text).strip()
        page_text = _normalize_text_nfkc(page_text)

        # source は“絶対パス”ではなく相対ベースにし、差分同期/永続化のIDを安定化
        source = f"private_docs:{rel}"

        documents.append(
            Document(
                page_content=page_text,
                metadata={
                    "source": source,
                    "relative_path": rel,
                    "file_path": str(path),
                    "filename": path.name,
                    "title": title,
                    **meta,
                },
            )
        )

    return documents


def _light_tex_cleanup(tex: str) -> str:
    """TeXを“読む用”に少しだけ整形。

    重要:
    - 完全なTeXパーサは作らない（スコープ外）
    - まずは「本文が読める」程度の最小処理
    """

    lines = []
    for line in tex.splitlines():
        stripped = line.strip()
        if stripped.startswith("%"):
            continue
        lines.append(line)

    return "\n".join(lines)


def _load_notion_documents(
    *,
    notion_api_key: str,
    notion_database_id: str | None,
    notion_page_ids: list[str],
) -> List[Document]:
    """Notionからプライベート文書を取得してDocument化する。

    前提:
    - Notionの公式APIを使います。
    - Integration token(NOTION_API_KEY) が必要です。
    - 対象のDatabase/PageをそのIntegrationに共有してください。

    取得範囲は簡易版:
    - ページのブロック本文をプレーンテキスト相当で連結
    """

    try:
        from notion_client import Client
    except Exception:
        return []

    client = Client(auth=notion_api_key)
    docs: List[Document] = []

    page_ids: list[str] = []
    if notion_page_ids:
        page_ids.extend(notion_page_ids)

    if notion_database_id:
        # データベース内のページ一覧を取得
        # NOTE: ページ数が多い場合はページングが必要だが、まずは最小で。
        try:
            resp = client.databases.query(database_id=notion_database_id)
            for r in resp.get("results", []):
                pid = r.get("id")
                if pid:
                    page_ids.append(pid)
        except Exception:
            pass

    # 重複除去しつつ順序保持
    seen = set()
    unique_page_ids = []
    for pid in page_ids:
        if pid in seen:
            continue
        seen.add(pid)
        unique_page_ids.append(pid)

    for pid in unique_page_ids:
        try:
            page = client.pages.retrieve(page_id=pid)
        except Exception:
            continue

        title = _extract_notion_title(page)
        props = _extract_notion_properties(page)
        content = _extract_notion_blocks_text(client, pid)
        if not content.strip():
            continue

        last_edited_time = page.get("last_edited_time")
        url = page.get("url")

        # 重要: Notionページは構造が未整備でも検索できるよう、
        # まずはメタデータを本文先頭にも入れておく（RAGでの類似検索に効かせる）。
        meta_lines = [f"title: {title}"]
        if last_edited_time:
            meta_lines.append(f"last_edited_time: {last_edited_time}")
        if url:
            meta_lines.append(f"url: {url}")
        for k, v in sorted(props.items()):
            if v is None or v == "":
                continue
            if isinstance(v, list):
                meta_lines.append(f"{k}: {', '.join(str(x) for x in v if str(x).strip())}")
            else:
                meta_lines.append(f"{k}: {v}")

        meta_block = "[NOTION_METADATA]\n" + "\n".join(meta_lines)
        page_text = (meta_block + "\n\n" + content).strip()
        page_text = _normalize_text_nfkc(page_text)

        docs.append(
            Document(
                page_content=page_text,
                metadata={
                    "source": f"notion:page:{pid}",
                    "title": title,
                    "notion_page_id": pid,
                    "notion_url": url,
                    "notion_last_edited_time": last_edited_time,
                    **props,
                },
            )
        )

    return docs


def _extract_notion_title(page: dict) -> str:
    """Notionページのtitleをできる範囲で抽出。"""

    props = page.get("properties") or {}
    for _, v in props.items():
        if v.get("type") == "title":
            parts = v.get("title") or []
            return "".join((p.get("plain_text") or "") for p in parts).strip() or "Untitled"
    return "Untitled"


def _extract_notion_properties(page: dict) -> dict:
    """Notionページのプロパティをフラットなメタデータ辞書へ。

    目的:
    - audience / date / project / dataset などのメタ情報を保持し、
      後段でフィルタや再ランキングに使えるようにする。

    注意:
    - Notionのプロパティ型は多いので、ここでは主要な型を“雑に”文字列化する。
    - 未対応型はJSON文字列にフォールバック。
    """

    props = page.get("properties") or {}
    out: dict = {}

    for name, p in props.items():
        try:
            ptype = p.get("type")
            if ptype == "title":
                continue

            if ptype == "rich_text":
                out[name] = "".join((t.get("plain_text") or "") for t in (p.get("rich_text") or [])).strip()
            elif ptype == "select":
                sel = p.get("select")
                out[name] = (sel.get("name") if isinstance(sel, dict) else "")
            elif ptype == "multi_select":
                ms = p.get("multi_select") or []
                out[name] = [m.get("name") for m in ms if isinstance(m, dict) and m.get("name")]
            elif ptype == "people":
                ppl = p.get("people") or []
                out[name] = [u.get("name") or u.get("id") for u in ppl if isinstance(u, dict)]
            elif ptype == "date":
                d = p.get("date")
                if isinstance(d, dict):
                    out[name] = d.get("start")
            elif ptype == "checkbox":
                out[name] = bool(p.get("checkbox"))
            elif ptype == "number":
                out[name] = p.get("number")
            elif ptype == "url":
                out[name] = p.get("url")
            elif ptype == "email":
                out[name] = p.get("email")
            elif ptype == "phone_number":
                out[name] = p.get("phone_number")
            else:
                # まずは落とさないこと優先
                out[name] = json.dumps(p.get(ptype), ensure_ascii=False)
        except Exception:
            continue

    # 空は落とす
    cleaned = {}
    for k, v in out.items():
        if v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        if isinstance(v, list) and not v:
            continue
        cleaned[k] = v
    return cleaned


def _extract_notion_blocks_text(client, page_id: str) -> str:
    """ページ配下のブロックをプレーンテキストとして連結（再帰対応）。"""

    def walk(block_id: str) -> list[str]:
        out: list[str] = []
        cursor = None

        while True:
            try:
                resp = client.blocks.children.list(block_id=block_id, start_cursor=cursor)
            except Exception:
                break

            for b in resp.get("results", []):
                t = _block_to_text(b)
                if t:
                    out.append(t)

                # 子ブロックを再帰で取得（リスト/トグル/テーブルなど）
                if b.get("has_children"):
                    bid = b.get("id")
                    if bid:
                        out.extend(walk(bid))

            if not resp.get("has_more"):
                break
            cursor = resp.get("next_cursor")

        return out

    return "\n".join(walk(page_id)).strip()


def _block_to_text(block: dict) -> str:
    """Notion blockをテキスト化（主要タイプのみ）。

    Zenn記事のように、paragraph/heading/list/table などを拾うと精度が上がる。
    """

    btype = block.get("type")
    data = block.get(btype) if btype else None
    if not isinstance(data, dict):
        return ""

    def rich_text_to_str(rich_list) -> str:
        return "".join((r.get("plain_text") or "") for r in (rich_list or [])).strip()

    if btype in {
        "paragraph",
        "heading_1",
        "heading_2",
        "heading_3",
        "bulleted_list_item",
        "numbered_list_item",
        "to_do",
        "quote",
        "callout",
    }:
        text = rich_text_to_str(data.get("rich_text"))
        if not text:
            return ""
        prefix = ""
        if btype.startswith("heading"):
            prefix = "# " if btype == "heading_1" else "## " if btype == "heading_2" else "### "
        elif btype == "bulleted_list_item":
            prefix = "- "
        elif btype == "numbered_list_item":
            prefix = "1. "
        elif btype == "to_do":
            checked = bool(data.get("checked"))
            prefix = "- [x] " if checked else "- [ ] "
        elif btype == "quote":
            prefix = "> "
        return (prefix + text).strip()

    if btype == "table_row":
        # table_row は cells に rich_text が入る
        cells = data.get("cells") or []
        row: list[str] = []
        for cell in cells:
            row.append(rich_text_to_str(cell))
        joined = "\t".join(x for x in row if x)
        return joined.strip()

    if btype == "code":
        lang = data.get("language")
        text = rich_text_to_str(data.get("rich_text"))
        if not text:
            return ""
        return f"```{lang or ''}\n{text}\n```".strip()

    # その他は最低限 rich_text があれば拾う
    text = rich_text_to_str(data.get("rich_text"))
    return text


def _load_manifest(path: Path) -> dict:
    if not path.exists():
        return {"version": 1, "parents": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"version": 1, "parents": {}}


def _save_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _doc_parent_id(doc: Document) -> str:
    # notion:page:<id> / /abs/path
    src = doc.metadata.get("source") or "unknown"
    if isinstance(src, str) and src.startswith("notion:page:"):
        return src
    return f"file:{src}"


def _sanitize_metadata_for_chroma(metadata: dict[str, Any]) -> dict[str, Any]:
    """Chromaが受け付けるscalar型（str/int/float/bool）へメタデータを正規化する。

    Chromaは list/dict など複合型のmetadataを拒否するため、
    - list/tuple/set: ", " で連結（要素が複合型ならJSON文字列化）
    - dict: JSON文字列化
    - None: 除外
    - それ以外: 可能な限りそのまま、ダメならstrへ
    """

    out: dict[str, Any] = {}
    for k, v in (metadata or {}).items():
        if v is None:
            continue

        if isinstance(v, (str, int, float, bool)):
            out[k] = v
            continue

        if isinstance(v, dict):
            try:
                out[k] = json.dumps(v, ensure_ascii=False, sort_keys=True)
            except Exception:
                out[k] = str(v)
            continue

        if isinstance(v, (list, tuple, set)):
            items: list[str] = []
            for item in list(v):
                if item is None:
                    continue
                if isinstance(item, (str, int, float, bool)):
                    items.append(str(item))
                else:
                    try:
                        items.append(json.dumps(item, ensure_ascii=False, sort_keys=True))
                    except Exception:
                        items.append(str(item))
            out[k] = ", ".join(items)
            continue

        # 例えば datetime 等
        out[k] = str(v)

    return out


def _build_chunks_with_ids(split_docs: list[Document]) -> tuple[list[Document], list[str]]:
    """分割済みDocumentに安定IDを付与する。

    - parent_id を metadata に入れる
    - id = parent_id::chunk::<n>
    """

    out_docs: list[Document] = []
    ids: list[str] = []

    counters: dict[str, int] = {}
    for d in split_docs:
        parent_id = _doc_parent_id(d)
        idx = counters.get(parent_id, 0)
        counters[parent_id] = idx + 1

        chunk_id = f"{parent_id}::chunk::{idx}"
        md = dict(d.metadata or {})
        md["parent_id"] = parent_id
        out_docs.append(
            Document(
                page_content=d.page_content,
                metadata=_sanitize_metadata_for_chroma(md),
            )
        )
        ids.append(chunk_id)

    return out_docs, ids


def _format_documents_for_context(
    documents: List[Document],
    max_chars: int = 12000,
) -> Tuple[str, List[str]]:
    """Document配列を「LLMに渡すコンテキスト文字列」と「ソース一覧」に整形。"""

    chunks: List[str] = []
    sources: List[str] = []
    total = 0

    for doc in documents:
        src = doc.metadata.get("source", "unknown")
        if src not in sources:
            sources.append(src)

        header = f"\n\n---\nSOURCE: {src}\n---\n"
        body = doc.page_content.strip()

        # サイズ制限（LLMのコンテキストに載せすぎないため）
        remaining = max_chars - total
        if remaining <= 0:
            break

        snippet = (header + body)[:remaining]
        chunks.append(snippet)
        total += len(snippet)

    return "".join(chunks).strip(), sources


def search_private_knowledge(
    query: str,
    docs_dir: str,
    *,
    enable_rag: bool,
    chroma_dir: str,
    google_api_key: str,
    embedding_model: str = "models/text-embedding-004",
    notion_api_key: str | None = None,
    notion_database_id: str | None = None,
    notion_page_ids: list[str] | None = None,
    k: int = 4,
) -> PrivateKnowledgeResult:
    """プライベート知見を検索し、LLMへ渡すcontextを作る。

    - RAGなし（デフォルト）: 全ドキュメントを「軽く」まとめて渡す
    - RAGあり: ベクトル検索で上位k件の関連断片のみ返す

    実装メモ:
    - RAGは依存関係が増えるので optional にしています。
    - 研究室規模の小さなメモ群なら、まずはRAGなしでも動くことが多いです。
    """

    clean_query, meta_filters = _parse_meta_query(query)

    documents = _load_text_files(docs_dir)

    # Notionが設定されていれば追加で読み込む
    if notion_api_key:
        documents.extend(
            _load_notion_documents(
                notion_api_key=notion_api_key,
                notion_database_id=notion_database_id,
                notion_page_ids=notion_page_ids or [],
            )
        )
    if not documents:
        return PrivateKnowledgeResult(
            mode="document",
            context=(
                "(No private documents found.)\n"
                "Place .md/.txt files under private_docs/ (or set PRIVATE_DOCS_DIR)."
            ),
            sources=[],
        )

    if not enable_rag:
        # metaフィルタがある場合は、documentモードのみ事前に絞り込む
        if meta_filters:
            filtered = [d for d in documents if _doc_matches_filters(d, meta_filters)]
            if not filtered:
                readable_filters = ", ".join(
                    f"{k}={','.join(v)}" for k, v in meta_filters.items() if v
                )
                return PrivateKnowledgeResult(
                    mode="document",
                    context=(
                        "(No private documents matched the provided meta filters.)\n"
                        f"Filters: {readable_filters or '(none)'}"
                    ),
                    sources=[],
                )
            documents = filtered
        # --- RAGなし: 全体をある程度のサイズに収めてLLMへ渡す ---
        context, sources = _format_documents_for_context(documents)
        return PrivateKnowledgeResult(mode="document", context=context, sources=sources)

    # --- RAGあり: 依存があるならベクトル検索を試す ---
    try:
        # ここから下は optional dependencies が必要
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from langchain_chroma import Chroma
    except Exception:
        # 依存がない場合は自動的に document モードへフォールバック
        context, sources = _format_documents_for_context(documents)
        return PrivateKnowledgeResult(mode="document", context=context, sources=sources)

    # --- まずインデックスを差分同期（.chroma 生成もここで行う） ---
    build_private_rag_index(
        docs_dir=docs_dir,
        chroma_dir=chroma_dir,
        google_api_key=google_api_key,
        embedding_model=embedding_model,
        notion_api_key=notion_api_key,
        notion_database_id=notion_database_id,
        notion_page_ids=notion_page_ids,
        documents=documents,
    )

    # ここから検索（vectorstoreは同じ設定で開く）
    em = (embedding_model or "models/text-embedding-004").strip()
    if em and not em.startswith("models/"):
        em = f"models/{em}"
    embeddings = GoogleGenerativeAIEmbeddings(model=em, google_api_key=google_api_key)
    persist_dir = Path(chroma_dir)
    vectorstore = Chroma(
        collection_name="private_docs",
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    # 検索
    fetch_k = max(20, k * 5)
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": fetch_k},
    )
    retrieved = retriever.invoke(clean_query or query)

    # まずフィルタ→次に親単位の重複抑制＋新しい順を少し優先
    if meta_filters:
        retrieved = [d for d in retrieved if _doc_matches_filters(d, meta_filters)]
    retrieved = _rerank_and_dedupe(retrieved, k=k)

    if not retrieved:
        readable_filters = ", ".join(
            f"{k}={','.join(v)}" for k, v in meta_filters.items() if v
        )
        return PrivateKnowledgeResult(
            mode="rag",
            context=(
                "(No private documents matched the provided meta filters.)\n"
                f"Filters: {readable_filters or '(none)'}"
            ),
            sources=[],
        )

    context, sources = _format_documents_for_context(retrieved)
    return PrivateKnowledgeResult(mode="rag", context=context, sources=sources)


def build_private_rag_index(
    *,
    docs_dir: str,
    chroma_dir: str,
    google_api_key: str,
    embedding_model: str = "models/text-embedding-004",
    notion_api_key: str | None = None,
    notion_database_id: str | None = None,
    notion_page_ids: list[str] | None = None,
    documents: list[Document] | None = None,
) -> dict:
    """RAGインデックス（Chroma）だけを作成/差分同期する。

    - 検索（retrieval）は行わない
    - `.chroma/manifest.json` を使って親ドキュメント単位に差分同期する
    """

    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from langchain_chroma import Chroma
    except Exception as e:
        raise RuntimeError(
            "RAG dependencies are missing. Install requirements-rag.txt (pip install -r requirements-rag.txt)."
        ) from e

    # ドキュメント収集
    docs = list(documents) if documents is not None else _load_text_files(docs_dir)
    if notion_api_key:
        docs.extend(
            _load_notion_documents(
                notion_api_key=notion_api_key,
                notion_database_id=notion_database_id,
                notion_page_ids=notion_page_ids or [],
            )
        )

    persist_dir = Path(chroma_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    if not docs:
        return {
            "ok": True,
            "chroma_dir": str(persist_dir),
            "total_docs": 0,
            "changed_parents": 0,
            "removed_parents": 0,
            "added_chunks": 0,
        }

    # embeddings
    em = (embedding_model or "models/text-embedding-004").strip()
    if em and not em.startswith("models/"):
        em = f"models/{em}"
    embeddings = GoogleGenerativeAIEmbeddings(model=em, google_api_key=google_api_key)

    vectorstore = Chroma(
        collection_name="private_docs",
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    manifest_path = persist_dir / "manifest.json"
    manifest = _load_manifest(manifest_path)
    parents: dict = manifest.get("parents") or {}

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)

    # 差分同期（親ドキュメント単位）
    current_parent_ids = set()
    changed_docs: list[Document] = []
    changed_hashes: dict[str, str] = {}

    for d in docs:
        parent_id = _doc_parent_id(d)
        current_parent_ids.add(parent_id)
        try:
            md_json = json.dumps(d.metadata or {}, ensure_ascii=False, sort_keys=True)
        except Exception:
            md_json = "{}"
        h = _sha256(d.page_content + "\n" + md_json)
        prev = parents.get(parent_id, {})
        if prev.get("hash") == h:
            continue
        changed_docs.append(d)
        changed_hashes[parent_id] = h

    removed_parent_ids = [pid for pid in list(parents.keys()) if pid not in current_parent_ids]
    for pid in removed_parent_ids:
        old_chunk_ids = parents.get(pid, {}).get("chunk_ids") or []
        try:
            if old_chunk_ids:
                vectorstore.delete(ids=old_chunk_ids)
        except Exception:
            pass
        parents.pop(pid, None)

    added_chunks = 0
    if changed_docs:
        for d in changed_docs:
            pid = _doc_parent_id(d)
            old_chunk_ids = parents.get(pid, {}).get("chunk_ids") or []
            try:
                if old_chunk_ids:
                    vectorstore.delete(ids=old_chunk_ids)
            except Exception:
                pass

        split_docs = splitter.split_documents(changed_docs)
        chunk_docs, chunk_ids = _build_chunks_with_ids(split_docs)
        if chunk_docs:
            vectorstore.add_documents(chunk_docs, ids=chunk_ids)
            added_chunks = len(chunk_docs)

        per_parent: dict[str, list[str]] = {}
        for cid in chunk_ids:
            parent_id = cid.split("::chunk::", 1)[0]
            per_parent.setdefault(parent_id, []).append(cid)

        for parent_id, ids_for_parent in per_parent.items():
            parents[parent_id] = {
                "hash": changed_hashes.get(parent_id, parents.get(parent_id, {}).get("hash")),
                "chunk_ids": ids_for_parent,
            }

        manifest["version"] = 1
        manifest["parents"] = parents
        _save_manifest(manifest_path, manifest)

    return {
        "ok": True,
        "chroma_dir": str(persist_dir),
        "total_docs": len(docs),
        "changed_parents": len({_doc_parent_id(d) for d in changed_docs}),
        "removed_parents": len(removed_parent_ids),
        "added_chunks": added_chunks,
    }
