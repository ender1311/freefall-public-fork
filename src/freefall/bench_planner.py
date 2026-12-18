"""`freefall bench planner`: what each speed level costs on your planner.

One planner turn per run, as the loop sends it (system prompt, context,
screenshot), on the current screen at each level's size, quality and
thinking. Nothing is executed: the reply is only timed. Each run is one
paid model call on a cloud provider.
"""

from __future__ import annotations

import time
from dataclasses import replace
from statistics import median
from typing import Callable

from PIL import Image

from .brain.prompt import build_context, system_prompt
from .capture.gate import encode_jpeg
from .commands import coordinate_space
from .config import SPEEDS, Config
from .providers import get_provider
from .providers.base import Message
from .types import Frame

TASK = "Say in one short line which app is in front, then write done."


async def turn(provider, frame: Frame, max_tokens: int) -> tuple[float, float, float, int | None]:
    """(first token, first line, whole reply) in ms, and the input tokens the provider reported."""
    space = coordinate_space(provider, "auto")
    context = build_context(task=TASK, frame=frame, turn=1, max_turns=6, held="", confirmed=[], feedback=[])
    messages = [Message("system", system_prompt(space, app_client=True)), Message("user", context)]
    t0 = time.perf_counter()
    first = line = None
    async for chunk in provider.stream(messages, images=[frame], max_tokens=max_tokens):
        now = (time.perf_counter() - t0) * 1000
        first = first if first is not None else now
        if line is None and "\n" in chunk:
            line = now
    total = (time.perf_counter() - t0) * 1000
    timing = getattr(provider, "timing", None)
    return first or total, line or total, total, getattr(timing, "input_tokens", None)


async def bench_planner(cfg: Config, grab: Callable[[int], Image.Image], runs: int, out=print) -> int:
    out(f"planner {cfg.provider}: {runs} run(s) per level on the current screen; nothing is executed")
    rows = []
    for level, knobs in SPEEDS.items():
        lcfg = replace(cfg, speed=level, **knobs)
        img = grab(lcfg.max_edge)
        frame = Frame(encode_jpeg(img, lcfg.jpeg_quality), img.width, img.height, 0.0)
        provider = get_provider(cfg.provider, lcfg)
        times = []
        try:
            for _ in range(runs):
                times.append(await turn(provider, frame, cfg.max_tokens))
        except Exception as exc:
            out(f"{level}: failed: {type(exc).__name__}: {str(exc)[:160]}")
            continue
        tokens = times[-1][3]
        rows.append(level)
        out(
            f"{level:<8} {img.width}x{img.height} {len(frame.jpeg) // 1024:>4} KB"
            f"  first token {median(t[0] for t in times):>6.0f} ms"
            f"  first line {median(t[1] for t in times):>6.0f} ms"
            f"  reply {median(t[2] for t in times):>6.0f} ms" + (f"  {tokens} input tokens" if tokens else "")
        )
    if not rows:
        return 1
    out(
        'Pick one in Settings > Models > Speed, or `speed = "fastest"` in ~/.config/freefall/config.toml.\n'
        "The first line is when the first action can start. Over about 3000 ms, a faster model "
        "helps more than any level (README: Speed and quality)."
    )
    return 0
