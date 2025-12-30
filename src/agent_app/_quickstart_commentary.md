# コードの読み方（初心者向け）

このプロジェクトは“最小構成で動く”ことを優先しています。

- 設定: src/agent_app/config.py
- プライベート文書: src/agent_app/knowledge.py
- エージェント定義: src/agent_app/agents.py
- LangGraph（つなぎ込み）: src/agent_app/graph.py
- 実行入口: src/agent_app/__main__.py

まずは __main__.py -> graph.py -> agents.py -> knowledge.py の順に読むと理解しやすいです。
