"""顺序推进一次 Agent 取证回合，具体工具和答案交付由调用方挂载。"""

from collections.abc import Callable, Iterator
from enum import Enum, auto
from typing import TypeVar


class AdaptiveActionError(RuntimeError):
    """模型动作在当前请求中无法解析或执行。"""


class LoopControl(Enum):
    """继续收集观察，或结束探索并提交当前可用结果。"""

    CONTINUE = auto()
    FINISH = auto()


Decision = TypeVar("Decision")
Outcome = TypeVar("Outcome")


def run_agent_loop(
    decisions: Iterator[Decision],
    apply: Callable[[Decision], Outcome | LoopControl],
    finish: Callable[[], Outcome],
    recover_decision: Callable[[AdaptiveActionError], Outcome],
) -> Outcome:
    """一次应用一个决策。下一轮模型只在当前动作及观察落地后运行。"""
    while True:
        try:
            decision = next(decisions, None)
        except AdaptiveActionError as exc:
            return recover_decision(exc)
        if decision is None:
            return finish()
        result = apply(decision)
        if result is LoopControl.FINISH:
            return finish()
        if result is not LoopControl.CONTINUE:
            return result
