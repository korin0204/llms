from __future__ import annotations

from typing import Literal, TypedDict

from langchain_core.messages import BaseMessage

from .agent_impl.fact_check import FactCheckReport
from .agent_impl.router import RouteDecision


class AgentState(TypedDict):
    """グラフ全体で共有する状態。"""

    messages: list[BaseMessage]
    private_summary: str
    web_summary: str

    route: Literal["auto", "search", "analysis"]
    route_decision: RouteDecision | None

    draft: str
    critic: str
    fact_report: FactCheckReport | None
    iteration: int
    max_iterations: int
    pending_web_queries: list[str]

    final_answer: str

    # meta augmentation
    meta_decision: dict | None
    stop_early: bool

    # supervisor flow
    next: str
    supervisor_steps: int
    supervisor_max_steps: int
    supervisor_check: dict | None
    last_private_summary: str
    last_web_summary: str
    no_new_info_workers: list[str]
    worker_last_input: dict[str, str]
