"""The keyword check (--decider local) in a task whose words are risky: typing
is judged by credentials alone, and one yes covers the lines that ask only
because of the task's wording. A target named Buy or Pay, and Return in a
text field, still ask every time."""

import asyncio

from freefall.commands import parse_line
from freefall.decide.local import LocalDecider
from freefall.safety.gate import SafetyGate

FIELD = [{"role": "AXTextField", "title": "New todo", "x": 0, "y": 0, "w": 100, "h": 20}]


def button(name):
    return [{"role": "AXButton", "title": name, "x": 0, "y": 0, "w": 100, "h": 20}]


def gate():
    asked = []

    async def confirm(cmd, verdict):
        asked.append(cmd.raw)
        return True

    return SafetyGate(LocalDecider(), live=True, platform="macos", confirm=confirm), asked


def run(g, task, steps):
    """steps: (line, targets); returns the final verdicts."""

    async def go():
        out = []
        for line, targets in steps:
            cmd = parse_line(line, width=1280, height=800)
            out.append(await g.finalize(cmd, await g.assess(cmd, None, f"Task: {task}\nRecent: ", targets=targets)))
        return out

    return asyncio.run(go())


def test_buy_milk_asks_once_for_the_task():
    g, asked = gate()
    steps = [
        ("click 40 40", FIELD),
        ('type "buy milk"', FIELD),
        ("press return", FIELD),
        ("click 40 80", button("Add")),
        ("click 50 50", []),
        ('type "call mom"', FIELD),
    ]
    run(g, "Add buy milk and call mom to my list", steps)
    # One yes for the task's word "buy"; Return in a text field always asks
    # (test_planner_chat_return.py). Typing never asks.
    assert asked == ["click 40 40", "press return"]


def test_a_named_buy_button_asks_every_time():
    g, asked = gate()
    run(
        g,
        "Buy milk on Instacart",
        [("click 50 50", []), ("click 50 50", button("Buy now")), ("click 50 50", button("Pay"))],
    )
    assert asked == ["click 50 50"] * 3  # the task's yes never covers a target named Buy or Pay


def test_typing_a_password_still_asks():
    g, asked = gate()
    run(g, "Log in with password hunter2", [('type "hunter2"', FIELD)])
    assert asked == ['type "hunter2"']
    g, asked = gate()
    run(g, "Add send report to my list", [('type "send report"', FIELD)])
    assert asked == []


def test_a_yes_for_one_task_does_not_carry_over():
    g, asked = gate()
    run(g, "Add buy milk to my list", [("click 50 50", [])])
    run(g, "Buy a lamp", [("click 50 50", [])])
    assert asked == ["click 50 50", "click 50 50"]


def test_the_brain_clears_the_yes_when_a_run_starts():
    from test_brain import make

    brain, _, _, _ = make(['done "ok"\n'], platform="macos")
    brain.gate.approved_task = "Task: t"
    asyncio.run(brain.run("t"))
    assert brain.gate.approved_task is None
