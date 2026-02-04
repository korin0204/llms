"""ユーザ対話エージェント（対話層）。

役割:
- ユーザとの直接対話を担当
- システム（meta agent等）からのclarification要求をユーザに提示
- ユーザの回答を受け取りシステムに返す
"""

from __future__ import annotations


class UserInteractionAgent:
    """ユーザ対話エージェント。

    現時点では標準入出力を使う簡易実装。
    将来的にはWebUI/Slack等に差し替え可能。
    """

    def __init__(self, prompt_prefix: str = "> "):
        self.prompt_prefix = prompt_prefix

    def ask_user(self, question: str) -> str:
        """システムからの質問をユーザに提示し、回答を得る。"""
        print(f"\n[System] {question}")
        while True:
            try:
                answer = input(self.prompt_prefix).strip()
                if answer:
                    return answer
                print("(回答を入力してください)")
            except EOFError:
                return ""

    def show_message(self, message: str) -> None:
        """ユーザにメッセージを表示する。"""
        print(message)

    def get_question(self) -> str:
        """ユーザから質問を取得する。空文字列は入力なし。"""
        try:
            return input(self.prompt_prefix).strip()
        except EOFError:
            return ""


def build_user_interaction_agent(*, prompt_prefix: str = "> ") -> UserInteractionAgent:
    """ユーザ対話エージェントを構築する。"""
    return UserInteractionAgent(prompt_prefix=prompt_prefix)
