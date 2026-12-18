"""The speed lever (config SPEEDS): what each level sets, that a knob the user
set wins, and what reaches the providers, Ollama and the app."""

import asyncio
import json
from tempfile import TemporaryDirectory

import httpx
import pytest
from websockets.asyncio.client import unix_connect
from websockets.asyncio.server import unix_serve

from freefall.config import SPEEDS, Config, ConfigError, load_config
from freefall.providers import get_provider, openai_compatible
from freefall.providers.base import Message
from freefall.server import Hub


@pytest.fixture(autouse=True)
def no_user_config(monkeypatch, tmp_path):
    monkeypatch.setattr("freefall.config.CONFIG_PATHS", [])
    for name in ("FREEFALL_SPEED", "FREEFALL_THINKING", "FREEFALL_MAX_EDGE", "FREEFALL_VERIFY_DONE"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("speed", list(SPEEDS))
def test_each_level_sets_its_knobs(speed):
    cfg = load_config(overrides={"speed": speed})
    for key, value in SPEEDS[speed].items():
        assert getattr(cfg, key) == value, key


def test_fast_is_the_default_and_keeps_the_tuned_values():
    cfg = load_config()
    assert cfg.speed == "fast"
    assert (cfg.max_edge, cfg.jpeg_quality, cfg.verify_done, cfg.thinking) == (1280, 70, True, "auto")


def test_a_knob_the_user_set_wins_over_the_level(monkeypatch, tmp_path):
    monkeypatch.setenv("FREEFALL_VERIFY_DONE", "1")
    path = tmp_path / "c.toml"
    path.write_text('speed = "fastest"\nmax_edge = 1600\n', encoding="utf-8")
    cfg = load_config(path)
    assert cfg.max_edge == 1600 and cfg.verify_done is True  # set by the user
    assert cfg.jpeg_quality == 60 and cfg.thinking == "off"  # from fastest


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"speed": "turbo"}, "speed must be one of"),
        ({"thinking": "max"}, "thinking must be"),
        ({"max_edge": 64}, "max_edge"),
    ],
)
def test_bad_values_are_named(overrides, message):
    with pytest.raises(ConfigError, match=message):
        load_config(overrides=overrides)


def test_a_working_directory_config_cannot_turn_thinking_on(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "freefall.toml").write_text('speed = "quality"\nthinking = "on"\n', encoding="utf-8")
    monkeypatch.setattr("freefall.config.CONFIG_PATHS", [tmp_path / "freefall.toml"])
    monkeypatch.setattr("freefall.config.CWD_CONFIG", tmp_path / "freefall.toml")
    cfg = load_config()
    assert cfg.speed == "fast" and cfg.thinking == "auto"
    assert "ignoring speed, thinking" in capsys.readouterr().err


def provider(spec, thinking):
    return get_provider(spec, Config(thinking=thinking))


def test_quality_lets_models_think():
    assert provider("gemini:gemini-3.1-flash-lite", "off").thinking == {"thinkingLevel": "minimal"}
    assert provider("gemini:gemini-3.1-flash-lite", "on").thinking is None  # the model's own default
    msgs = [Message("user", "hi")]
    assert provider("openrouter:x/y", "off").payload(msgs, [], 10)["reasoning"] == {"enabled": False}
    assert "reasoning" not in provider("openrouter:x/y", "on").payload(msgs, [], 10)
    assert provider("deepseek:deepseek-chat", "off").payload(msgs, [], 10)["thinking"] == {"type": "disabled"}
    assert "thinking" not in provider("deepseek:deepseek-chat", "on").payload(msgs, [], 10)
    assert provider("ollama:qwen4", "off").payload(msgs, [], 10)["think"] is False
    assert "think" not in provider("ollama:qwen4", "on").payload(msgs, [], 10)
    assert provider("openai:gpt-6-luna", "on").efforts == []


def test_ollama_keeps_the_model_loaded_and_warms_it(monkeypatch):
    p = get_provider("ollama:qwen4", Config(ollama={"keep_alive": "45m"}))
    assert p.payload([Message("user", "hi")], [], 10)["keep_alive"] == "45m"
    assert "keep_alive" not in get_provider("lmstudio:m", Config()).payload([Message("user", "hi")], [], 10)
    seen = []

    def handle(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"done": True})

    mock = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(openai_compatible, "client", lambda base_url: mock)
    asyncio.run(p.warm())
    assert seen == [("/api/generate", {"model": "qwen4", "keep_alive": "45m"})]


def test_the_app_is_told_the_levels_screen_size():
    async def created(cfg):
        with TemporaryDirectory(dir="/tmp") as tmp:
            hub = Hub(cfg)
            async with (
                unix_serve(hub.websocket, tmp + "/ws"),
                unix_connect(tmp + "/ws", uri="ws://localhost/v1/session") as ws,
            ):
                await ws.send(json.dumps({"type": "session.create", "data": {"mode": "dry-run"}}))
                async with asyncio.timeout(5):
                    while (ev := json.loads(await ws.recv()))["type"] != "session.created":
                        pass
                return ev["data"]["capture"]

    cfg = load_config(overrides={"speed": "fastest", "provider": "fake:demo", "decider": "local"})
    assert asyncio.run(created(cfg)) == {"max_edge": 1024, "jpeg_quality": 60}


def test_bench_planner_times_each_level_on_the_same_screen():
    from PIL import Image

    from freefall.bench_planner import bench_planner

    lines = []
    grab = lambda edge: Image.new("RGB", (edge, edge * 9 // 16), "white")  # noqa: E731
    cfg = load_config(overrides={"provider": "fake:demo", "decider": "local"})
    assert asyncio.run(bench_planner(cfg, grab, runs=1, out=lines.append)) == 0
    rows = [line for line in lines if " ms  first line " in line]
    assert [r.split()[:2] for r in rows] == [["fastest", "1024x576"], ["fast", "1280x720"], ["quality", "1280x720"]]


def test_auto_thinking_is_per_request_on_ollama():
    p = get_provider("ollama:qwen4", Config(thinking="auto"))
    off = p.payload([], [], 600)
    assert off["think"] is False and off["max_tokens"] == 600
    p.think_now = True
    on = p.payload([], [], 600)
    assert "think" not in on and on["max_tokens"] == 2100  # thinking tokens count in Ollama's budget
    assert on["reasoning_effort"] == "low"
    p = get_provider("ollama:qwen4", Config(thinking="off"))
    p.think_now = True
    assert p.payload([], [], 600)["think"] is False


def test_the_loop_thinks_without_elements_or_after_a_reply_with_no_command():
    import asyncio

    from freefall.elements import ElementStore
    from test_brain import make

    seen = []
    brain, provider, _, _ = make(["I will click Cancel.\n", 'done "ok"\n'])
    stream = provider.stream

    def spy(*a, **k):
        seen.append(provider.think_now)
        return stream(*a, **k)

    provider.stream = spy
    provider.think_now = None
    brain.elements = ElementStore()
    table = [{"n": 1, "role": "AXButton", "title": "Cancel", "x": 10, "y": 10, "w": 80, "h": 30}]
    brain.elements.receive(
        {"table": "e1", "frame_seq": brain.ring.newest().seq, "frame": [1280, 831], "elements": table}
    )
    asyncio.run(brain.run("cancel that"))
    assert seen == [False, True]  # an element list: no thinking, until a reply misses its command

    seen.clear()
    brain, provider, _, _ = make(['done "ok"\n'])
    provider.stream, stream = spy, provider.stream
    asyncio.run(brain.run("t"))
    assert seen == [True]  # no element list: the model aims by eye
