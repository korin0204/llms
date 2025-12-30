# LangGraph: Private Knowledge + Web Research (Gemini + Tavily)

研究室内のプライベート知見（Notion + ローカル文書）と外部検索（Tavily）を統合して、研究の助言を返す **マルチエージェント**（LangGraph）サンプルです。

主な構成:

- **Private Agent**: ローカル文書/Notionから関連情報を抽出（RAGは任意）
- **Web Agent**: Tavilyで外部検索し、要点とソースを整理
- **Advisor Agent**: 上記を統合して助言を作成

## 0. できること（機能一覧）

- **プライベート知見の統合**: `private_docs/` の `.md/.txt/.tex/.pdf` + `private_docs/metadata.json`
- **Notion取り込み（任意）**: DatabaseまたはPageから本文抽出しメタデータ保持
- **外部検索**: Tavilyで検索して要点/ソースを整理
- **2つのワークフロー**
	- `--flow router`: `auto/search/analysis`（analysisは反復改善ループ）
	- `--flow supervisor`: supervisorが次のworker（private/web/advisor/finish）を選ぶ
- **メタフィルタ（汚染低減）**: `meta:project=... meta:tags=... meta:after=...` 等で検索断片を絞る
- **RAG（任意）**: Chroma永続（`.chroma/`）+ 差分同期（`manifest.json`）+ MMR取得、`--build-rag` でインデックス作成のみ
- **デバッグ**: `DEBUG=1` / `AGENT_DEBUG=1` で中間出力を色付き表示
- **堅牢化**: Geminiの出力形式揺れ、クォータ/モデル/ツール非対応などの失敗に対してヒントを返す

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

## 2. 設定（.env / APIキー）

`.env.example` を `.env` にコピーして、キーや挙動を設定してください。

必須:

- `GOOGLE_API_KEY`: Gemini API
- `TAVILY_API_KEY`: Tavily Search

よく使う（任意）:

- `GEMINI_MODEL_PRIVATE` / `GEMINI_MODEL_PUBLIC`: 使うGeminiモデル名
- `GEMINI_EMBEDDING_MODEL`: RAG用の埋め込みモデル（例: `models/text-embedding-004`）
- `ENABLE_RAG`: `1` でRAG有効（RAG依存が必要。入っていないなら `0` にする）
- `CHROMA_DIR`: Chroma永続化ディレクトリ（例: `.chroma`）
- `PRIVATE_DOCS_DIR`: ローカル文書ディレクトリ（デフォルト: `private_docs`）
- `PRIVATE_DOCS_METADATA_FILE`: `metadata.json` を別パスに置く場合に指定（空なら `PRIVATE_DOCS_DIR/metadata.json`）
- `ENABLE_PRIVATE_DOCS_FRONTMATTER`: 互換用（非推奨）。`1` でfrontmatter解析を有効化
- `NOTION_API_KEY` / `NOTION_DATABASE_ID` / `NOTION_PAGE_IDS`: Notion取り込み
- `ENABLE_META_AGENT` / `META_AGENT_*`: メタ付与エージェント
- `DEBUG`（または `AGENT_DEBUG`）: `1` で中間ログ表示

補足:

- dotenvの読込はPython側で行います（`source .env` は不要）。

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

## 4. 実行（CLI）

利用できるCLIオプションは以下で確認できます。

```bash
python -m agent_app --help
```

### 4.1 単発で質問（全パターン）

#### A) routerフロー（デフォルト）

```bash
python -m agent_app --flow router --question "XXXについて、研究室の過去知見と外部情報を踏まえて次の実験計画を提案して"
```

`--mode` の違い:

```bash
# auto: routerが search vs analysis を判断
python -m agent_app --flow router --mode auto --question "..."

# search: 収集（private/web）→統合（advisor）をワンショット
python -m agent_app --flow router --mode search --question "..."

# analysis: draft→critic→fact-check→revise→judge を反復して品質を上げる
python -m agent_app --flow router --mode analysis --max-iterations 3 --question "..."
```

#### B) supervisorフロー（supervisorが次に呼ぶworkerを選ぶ）

```bash
python -m agent_app --flow supervisor --question "..."
```

補足:

- `--mode` は supervisorフローでは基本的に意味を持ちません（互換のため指定は可能です）。
- supervisorは状況に応じて `private/web/advisor/finish` を選び、必要十分な回数で止めます。

### 4.2 対話モード（全パターン）

`--question` を省略すると対話モードになります。対話モードでも `--flow` / `--mode` は指定できます。

```bash
# デフォルト（router + auto）
python -m agent_app

# router + analysis を対話で
python -m agent_app --flow router --mode analysis --max-iterations 3

# supervisor を対話で
python -m agent_app --flow supervisor
```

---

## 5. メタ情報の自動付与（最初に動くエージェント）

このアプリは実行開始直後に「メタ情報付与エージェント」を走らせ、質問文に `meta:` を自動で追加することがあります。

- すでに質問文に `meta:` が含まれている場合は **何もせずにそのまま流します**（ルートせずパススルー）。
- `meta:` が無い場合は、質問から `project/tags/audience/after/before` を推定して追加するか、曖昧なら「どの意図/いつの情報が欲しいか」を **差し戻し質問**として返します。

設定（`.env` / `.env.example`）:

- `ENABLE_META_AGENT=1`（無効化したい場合は0）
- `META_AGENT_SYSTEM_EXTRA=...`（システムプロンプト末尾に追記）
- `META_AGENT_ASSUME_LATEST=1`（多くのユーザは最新を求める、というバイアス）
- `META_AGENT_DEFAULT_RECENCY_DAYS=365`（latest時の目安）

---

## 6. RAG（任意）

### 6.1 追加依存（requirements-rag.txt）

RAGを有効化するには追加依存が必要です。

```bash
pip install -r requirements-rag.txt
```

RAG依存を入れていない場合は、`.env` で `ENABLE_RAG=0` にしてください。

### 6.2 RAGの有効化（.env）

`.env`（例）:

```dotenv
ENABLE_RAG=1
CHROMA_DIR=.chroma
GEMINI_EMBEDDING_MODEL=models/text-embedding-004
```

### 6.3 RAGインデックス作成だけ実行（--build-rag）

「RAGインデックス作成（差分同期）だけ」を実行して終了します。

```bash
python -m agent_app --build-rag
```

補足:

- 初回は、ローカル文書とNotionページをチャンク分割して埋め込みを作り、`CHROMA_DIR` に永続化します。
- 2回目以降は `manifest.json` を使って差分同期し、変更のあった文書だけ再埋め込みします（毎回全消ししません）。
- 取得は MMR（多様性を取りつつ関連度も維持）で上位断片を取得します。

### メタデータで「範囲を絞って」検索（コンテキスト汚染を減らす）

RAG取得後に、`meta:` で指定した条件に合う断片だけをLLMに渡します。

例:

```bash
python -m agent_app --flow router --mode analysis --question "次の実験案を出して meta:audience=M1 meta:after=2025-01-01"
```

対応（最小）:

- `meta:after=YYYY-MM-DD`（それ以降）
- `meta:before=YYYY-MM-DD`（それ以前）
- `meta:audience=...` / `meta:project=...` / `meta:tags=...` など（メタデータ一致）

※ 条件は「埋め込みに混ぜずに」フィルタにだけ使うので、検索精度が安定しやすいです。

---

## 7. ローカル文書のメタデータ（任意だが推奨）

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

---

## 8. Notion（任意）

研究室内の知見がNotionにある場合、Notion APIからページ本文を取得して「プライベート知見」として扱えます。

この実装では:

- 子ブロックを再帰的に辿って本文を抽出します（見出し/リスト/コード/テーブル行など主要タイプに対応）。
- Notionのページプロパティ（select/multi_select/date/people 等）をメタデータとして保持します。
- 検索に効かせるため、メタデータを本文先頭にも付与します（構造が未整備でも拾いやすくするため）。

セットアップ:

1) Notionで Internal Integration を作成
2) 対象のDatabaseまたはPageをそのIntegrationに共有
3) `.env` に設定

必須:

```dotenv
NOTION_API_KEY=...
```

どちらか一方:

```dotenv
NOTION_DATABASE_ID=...
```

または

```dotenv
NOTION_PAGE_IDS=page_id_1,page_id_2
```

---

## 9. 重要な注意（プライベート情報）

- このサンプルは **プライベート文書をLLMに送る**可能性があります。
- 実運用では、送信範囲の最小化・マスキング・オンプレ/専用環境などの検討が必要です。

---

## 10. トラブルシューティング

### 10.1 RAGが不要/依存が入っていない

- 症状: `chromadb` 等が無い、埋め込み周りで落ちる
- 対処: `pip install -r requirements-rag.txt` を入れるか、`.env` の `ENABLE_RAG=0`

補足:

- `--build-rag` は Tavily を使わないため、`TAVILY_API_KEY` 未設定でも実行できます（Geminiキーは必要です）。

### 10.2 Geminiモデル名が無効/非対応

- 症状: NOT_FOUND / model not supported
- 対処: `.env` の `GEMINI_MODEL_PRIVATE` / `GEMINI_MODEL_PUBLIC` を有効なモデル名に変更

### 10.3 tool/function calling 非対応

- 症状: Function calling is not enabled
- 対処: tool calling対応モデルに変更（利用可否は環境・APIバージョンで変わります）

### 10.4 クォータ（429/RESOURCE_EXHAUSTED）

- 症状: 429 / RESOURCE_EXHAUSTED
- 対処: 時間を置く、モデルを変更、必要なら `.env` の `ENABLE_RAG=0` で文書モードへ

### 10.5 中間ログ（デバッグ）

`.env`:

```dotenv
DEBUG=1
# または
AGENT_DEBUG=1
```


