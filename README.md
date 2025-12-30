# LangGraph: Private Knowledge + Web Research (Gemini + Tavily)

研究室内のプライベートな知見（ローカルのテキスト/Markdown）と、外部検索結果を組み合わせて研究の助言を返す **マルチエージェント**（LangGraph）サンプルです。

- **Private Agent**: Gemini(API)を使って、ローカルのプライベート文書から関連情報を抽出（RAGは“任意”）
- **Web Agent**: Tavilyで外部検索し、要点とソースを整理
- **Advisor Agent**: 上の2つを統合して研究助言を作成

> 注: 「RAGを使うか普通のドキュメントとして使うか未定」とのことなので、
> まずは **ドキュメントをそのまま参照するモード**を標準にし、
> `RAG` は依存関係を入れた場合だけ有効化できる設計にしています。

---

## 1. セットアップ（仮想環境）

macOS想定:

```bash
cd /Users/mizunoshoma/Desktop/tmp/llms
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.txt
pip install -e .
```

---

## 2. APIキー（必須）

`.env.example` を `.env` にコピーして、キーを設定してください。

- `GOOGLE_API_KEY`（必須）: Gemini API
- `TAVILY_API_KEY`（必須）: Tavily Search

（任意）
- `LANGSMITH_API_KEY` など（LangSmithでトレースしたい場合）

実行前に環境変数として読み込みます（例: `source .env` ではなく、python側でdotenv読み込み）。

---

## 3. プライベート文書の置き場所

`private_docs/` 配下に `.md` / `.txt` を置いてください。

追加で以下も対応しています:
- `.tex`（TeXソース）
- `.pdf`（pypdfで抽出）

さらにNotionを使う場合は、Notion API（Integration）経由でページ/DBを取り込めます（後述）。

例:
- `private_docs/meeting_2025-12-01.md`
- `private_docs/experiment_notes.txt`

---

## 4. 実行

単発で質問する:

```bash
python -m agent_app --question "XXXについて、研究室の過去知見と外部情報を踏まえて次の実験計画を提案して"
```

モード指定（router/分析ループ）:

```bash
# routerに任せる（デフォルト）
python -m agent_app --mode auto --question "..."

# 検索中心（ワンショット）
python -m agent_app --mode search --question "..."

# 分析中心（批評→検証→改稿を反復）
python -m agent_app --mode analysis --max-iterations 3 --question "..."
```

対話モード:

```bash
python -m agent_app
```

---

## 4.1 メタ情報の自動付与（最初に動くエージェント）

このアプリは実行開始直後に「メタ情報付与エージェント」を走らせ、質問文に `meta:` を自動で追加することがあります。

- すでに質問文に `meta:` が含まれている場合は **何もせずにそのまま流します**（ルートせずパススルー）。
- `meta:` が無い場合は、質問から `project/tags/audience/after/before` を推定して追加するか、曖昧なら「どの意図/いつの情報が欲しいか」を **差し戻し質問**として返します。

設定（`.env` / `.env.example`）:

- `ENABLE_META_AGENT=1`（無効化したい場合は0）
- `META_AGENT_SYSTEM_EXTRA=...`（システムプロンプト末尾に追記）
- `META_AGENT_ASSUME_LATEST=1`（多くのユーザは最新を求める、というバイアス）
- `META_AGENT_DEFAULT_RECENCY_DAYS=365`（latest時の目安）

---

## 5. RAGモード（任意）
```bash
python -m agent_app --build-rag
```

RAGを使いたい場合は、追加依存を入れて `ENABLE_RAG=1` を設定します。

```bash
pip install -r requirements-rag.txt
```

`.env`:

```
ENABLE_RAG=1
CHROMA_DIR=.chroma
```

補足:

- 初回実行時に、ローカル文書とNotionページをチャンク分割して埋め込みを作り、`CHROMA_DIR` に永続化します。
- 2回目以降は `manifest.json` を使って差分同期し、変更のあった文書だけ再埋め込みします（毎回全消ししません）。
- 検索は MMR（多様性を取りつつ関連度も維持）で上位 `k` 件を取得します。

### メタデータで「範囲を絞って」検索（コンテキスト汚染を減らす）

RAG取得後に、`meta:` で指定した条件に合う断片だけをLLMに渡します。

例:

```bash
python -m agent_app --mode analysis --question "次の実験案を出して meta:audience=M1 meta:after=2025-01-01"
```

対応（最小）:

- `meta:after=YYYY-MM-DD`（それ以降）
- `meta:before=YYYY-MM-DD`（それ以前）
- `meta:audience=...` / `meta:project=...` / `meta:tags=...` など（メタデータ一致）

※ 条件は「埋め込みに混ぜずに」フィルタにだけ使うので、検索精度が安定しやすいです。

---

## 6. 重要な注意（プライベート情報）

- このサンプルは **プライベート文書をLLMに送る**可能性があります。
- 実運用では、送信範囲の最小化・マスキング・オンプレ/専用環境などの検討が必要です。

---

## 7. Notion（任意）

研究室内の知見がNotionにある場合、Notion APIからページ本文を取得して「プライベート知見」として扱えます。

この実装では:

- 子ブロックを再帰的に辿って本文を抽出します（見出し/リスト/コード/テーブル行など主要タイプに対応）。
- Notionのページプロパティ（select/multi_select/date/people 等）をメタデータとして保持します。
	さらに検索に効かせるため、メタデータを本文先頭にも付与しています（構造が未整備でも拾いやすくするため）。

---

## 8. ローカル文書のメタデータ（任意）

ドキュメント本文にメタデータを直書きせず、`private_docs/metadata.json` に **ファイルパス→メタデータ** を集約して管理できます。

推奨: `private_docs/metadata.json`（JSONのみ）

```json
{
	"version": 1,
	"defaults": {"audience": "lab"},
	"files": {
		"meeting_2025-12-01.md": {
			"title": "週次ミーティング",
			"project": "connectome",
			"tags": ["meeting"],
			"date": "2025-12-01",
			"audience": "M1"
		},
		"subdir/experiment_notes.txt": {
			"title": "実験ノート",
			"project": "connectome",
			"tags": ["calcium", "pipeline"]
		}
	}
}
```

環境変数:

- `PRIVATE_DOCS_METADATA_FILE`（任意）: `metadata.json` の場所を明示（デフォルトは `private_docs/metadata.json`）

自動付与:

- ファイル名に `YYYY-MM-DD` が入っている場合は自動で `date` 推定します（indexに `date` があればそちらを優先）。
- `file_mtime`（更新時刻）も自動で付与され、`meta:after/before` の判定に使われます。

後方互換（非推奨）:

- `ENABLE_PRIVATE_DOCS_FRONTMATTER=1` のときだけ、md/txt先頭の `--- ... ---` frontmatter を読みます。

1) Notionで Internal Integration を作成
2) 対象のDatabaseまたはPageをそのIntegrationに共有
3) `.env` に設定

必須:

```
NOTION_API_KEY=...
```

どちらか一方:

```
NOTION_DATABASE_ID=...
```

または

```
NOTION_PAGE_IDS=page_id_1,page_id_2
```


