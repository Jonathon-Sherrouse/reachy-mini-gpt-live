import json
import time
import base64
import asyncio
import contextlib
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call
from collections.abc import Callable, Awaitable, AsyncIterator

import numpy as np
import pytest
from websockets.asyncio.server import ServerConnection, serve

import reachy_mini_gpt_live.gpt_live as gpt_mod
import reachy_mini_gpt_live.huggingface_realtime as hf_mod
from reachy_mini_gpt_live.config import config
from reachy_mini_gpt_live.gpt_live import GPTLiveHandler, resample_pcm16
from reachy_mini_gpt_live.streaming import AdditionalOutputs
from reachy_mini_gpt_live.tools.core_tools import ToolSpec, ToolDependencies
from reachy_mini_gpt_live.tools.background_tool_manager import ToolState, ToolNotification


WAVE_SPEC: ToolSpec = {
    "type": "function",
    "name": "wave",
    "description": "Wave the antennas.",
    "parameters": {"type": "object", "properties": {"times": {"type": "integer"}}},
}

Behavior = Callable[[ServerConnection, list[dict[str, Any]]], Awaitable[None]]


async def _expect(live: ServerConnection, received: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    """Read client events until one of ``kind`` arrives."""
    while True:
        event: dict[str, Any] = json.loads(await live.recv())
        received.append(event)
        if event["type"] == kind:
            return event


async def _start(live: ServerConnection, received: list[dict[str, Any]]) -> dict[str, Any]:
    start = await _expect(live, received, "session.start")
    await live.send(json.dumps({"type": "session.started", "event_id": "e0", "session": {"id": "sess_test"}}))
    return start


@contextlib.asynccontextmanager
async def _fake_live(behavior: Behavior) -> AsyncIterator[tuple[str, list[dict[str, Any]]]]:
    received: list[dict[str, Any]] = []

    async def handle(live: ServerConnection) -> None:
        await behavior(live, received)

    async with serve(handle, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        yield f"ws://127.0.0.1:{port}", received


@pytest.fixture
def make_handler(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], GPTLiveHandler]:
    """Build handlers that talk to a fake Live server with a fixed prompt and one tool."""

    def build(url: str) -> GPTLiveHandler:
        monkeypatch.setattr(config, "OPENAI_API_KEY", "test-key")
        monkeypatch.setattr(config, "GPT_LIVE_URL", url)
        monkeypatch.setattr(gpt_mod, "get_session_instructions", lambda _instance_path=None: "Be Reachy.")
        monkeypatch.setattr(gpt_mod, "get_session_greeting_prompt", lambda: "Say hello.")
        monkeypatch.setattr(gpt_mod, "get_tool_specs", lambda: [WAVE_SPEC])
        return GPTLiveHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    return build


def _drain(handler: GPTLiveHandler) -> list[Any]:
    items: list[Any] = []
    while not handler.output_queue.empty():
        items.append(handler.output_queue.get_nowait())
    return items


def _messages(items: list[Any]) -> list[dict[str, Any]]:
    return [item.args[0] for item in items if isinstance(item, AdditionalOutputs)]


def _pcm_b64(samples: int, *, silent: bool = False) -> str:
    """Encode speech-like (nonzero) or digitally silent PCM, as GPT-Live streams both."""
    pcm = np.zeros(samples, dtype=np.int16) if silent else np.full(samples, 300, dtype=np.int16)
    return base64.b64encode(pcm.tobytes()).decode("ascii")


@pytest.mark.asyncio
async def test_session_start_describes_voice_audio_tools_and_greeting(
    make_handler: Callable[[str], GPTLiveHandler],
) -> None:
    """The first event opens a 16 kHz session whose backend owns the robot tools."""

    async def behavior(live: ServerConnection, received: list[dict[str, Any]]) -> None:
        await _start(live, received)
        await live.send(
            json.dumps({"type": "session.closed", "event_id": "e1", "reason": "close_requested", "usage": {}})
        )

    async with _fake_live(behavior) as (url, received):
        handler = make_handler(url)
        await asyncio.wait_for(handler._run_realtime_session(), 5)

    session = received[0]["session"]
    assert session["model"] == config.GPT_LIVE_MODEL
    assert session["audio"] == {"format": {"type": "audio/pcm", "rate": 16000}, "output": {"voice": "marin"}}
    assert session["instructions"].startswith("Be Reachy.")
    assert "- wave: Wave the antennas." in session["instructions"]
    backend = session["delegation"]["responses"]
    assert session["delegation"]["type"] == "responses"
    assert backend["model"] == config.GPT_LIVE_BACKEND_MODEL
    assert backend["tools"] == [dict(WAVE_SPEC)]
    assert session["input"] == [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Say hello."}]}
    ]
    assert handler._live is None
    assert not handler._session_restart_requested


@pytest.mark.asyncio
async def test_greeting_survives_a_refused_start_but_not_a_reconnect(
    make_handler: Callable[[str], GPTLiveHandler],
) -> None:
    """The greeting waits for a session that starts, and a reopened one does not greet again."""
    handler = make_handler("ws://unused")
    assert "input" in handler._session_config([WAVE_SPEC])
    assert "input" in handler._session_config([WAVE_SPEC])

    async def behavior(live: ServerConnection, received: list[dict[str, Any]]) -> None:
        await _start(live, received)
        await live.send(json.dumps({"type": "session.closed", "event_id": "e1", "reason": "expired", "usage": {}}))

    async with _fake_live(behavior) as (url, received):
        handler = make_handler(url)
        await asyncio.wait_for(handler._run_realtime_session(), 5)
        await asyncio.wait_for(handler._run_realtime_session(), 5)

    starts = [event["session"] for event in received if event["type"] == "session.start"]
    assert ["input" in session for session in starts] == [True, False]


@pytest.mark.asyncio
async def test_expired_session_is_reopened(make_handler: Callable[[str], GPTLiveHandler]) -> None:
    """A session the server ends at its duration limit is reopened while the app runs."""

    async def behavior(live: ServerConnection, received: list[dict[str, Any]]) -> None:
        await _start(live, received)
        await live.send(json.dumps({"type": "session.closed", "event_id": "e1", "reason": "expired", "usage": {}}))

    async with _fake_live(behavior) as (url, _received):
        handler = make_handler(url)
        await asyncio.wait_for(handler._run_realtime_session(), 5)

    assert handler._session_restart_requested


@pytest.mark.asyncio
async def test_refused_session_raises_with_server_message(make_handler: Callable[[str], GPTLiveHandler]) -> None:
    """A rejected session.start surfaces the server's error."""

    async def behavior(live: ServerConnection, received: list[dict[str, Any]]) -> None:
        await _expect(live, received, "session.start")
        error = {"code": "invalid_api_key", "message": "Incorrect API key", "type": "invalid_request_error"}
        await live.send(json.dumps({"type": "error", "event_id": "e0", "error": error}))

    async with _fake_live(behavior) as (url, _received):
        handler = make_handler(url)
        with pytest.raises(RuntimeError, match="invalid_api_key"):
            await asyncio.wait_for(handler._run_realtime_session(), 5)


@pytest.mark.asyncio
async def test_socket_dropped_after_session_closed_is_a_normal_end(
    make_handler: Callable[[str], GPTLiveHandler],
) -> None:
    """GPT-Live may drop the socket without a close frame after session.closed; that is not a crash to retry."""

    async def behavior(live: ServerConnection, received: list[dict[str, Any]]) -> None:
        await _start(live, received)
        await live.send(
            json.dumps({"type": "session.closed", "event_id": "e1", "reason": "close_requested", "usage": {}})
        )
        live.transport.abort()

    async with _fake_live(behavior) as (url, _received):
        handler = make_handler(url)
        await asyncio.wait_for(handler._run_realtime_session(), 5)

    assert not handler._session_restart_requested


@pytest.mark.asyncio
async def test_start_up_requires_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a key the handler fails with a pointer to the setting."""
    monkeypatch.setattr(config, "OPENAI_API_KEY", " ")
    handler = GPTLiveHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        await handler.start_up()


@pytest.mark.asyncio
async def test_delegated_function_call_runs_the_tool_and_resumes_the_backend(
    make_handler: Callable[[str], GPTLiveHandler], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A backend function call runs locally; its result goes back before the backend is resumed."""

    async def behavior(live: ServerConnection, received: list[dict[str, Any]]) -> None:
        await _start(live, received)
        item = {"type": "function_call", "name": "wave", "arguments": '{"times": 2}', "call_id": "call_1"}
        for backend_event in (
            {"type": "response.output_item.done", "item": item},
            {"type": "response.completed", "response": {"output": []}},
        ):
            envelope = {"type": "response.event", "event_id": "e", "delegation_id": "del_1", "event": backend_event}
            await live.send(json.dumps(envelope))
        await _expect(live, received, "response.create")

    async with _fake_live(behavior) as (url, received):
        handler = make_handler(url)
        started: list[str] = []

        async def run_tool_now(_manager: Any, call_id: str, tool_call_routine: Any, is_idle_tool_call: bool) -> Any:
            started.append(f"{tool_call_routine.tool_name} {tool_call_routine.args_json_str}")
            notification = ToolNotification(
                id=call_id,
                tool_name="wave",
                is_idle_tool_call=is_idle_tool_call,
                status=ToolState.COMPLETED,
                result={"waved": 2},
            )
            asyncio.get_running_loop().call_later(
                0.05, asyncio.ensure_future, handler._handle_tool_result(notification)
            )
            return SimpleNamespace(tool_id="tool-1")

        monkeypatch.setattr(type(handler.tool_manager), "start_tool", run_tool_now)
        await asyncio.wait_for(handler._run_realtime_session(), 5)

    assert started == ['wave {"times": 2}']
    sent = [event for event in received if event["type"] in ("response.item.create", "response.create")]
    assert sent == [
        {
            "type": "response.item.create",
            "item": {"type": "function_call_output", "call_id": "call_1", "output": '{"waved": 2}'},
        },
        {"type": "response.create"},
    ]


@pytest.mark.asyncio
async def test_backend_waits_for_every_parallel_call(
    make_handler: Callable[[str], GPTLiveHandler], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backend resumes once, after all function calls of its response have results."""
    handler = make_handler("ws://unused")
    sent: list[dict[str, Any]] = []

    async def record(event: dict[str, Any]) -> bool:
        sent.append(event)
        return True

    handler._send = record  # type: ignore[method-assign]
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", AsyncMock(return_value=SimpleNamespace(tool_id="t")))
    for call_id in ("call_a", "call_b"):
        item = {"type": "function_call", "name": "wave", "arguments": "{}", "call_id": call_id}
        await handler._on_backend_event("del_1", {"type": "response.output_item.done", "item": item})
    await handler._on_backend_event("del_1", {"type": "response.completed"})

    for call_id in ("call_a", "call_b"):
        assert {"type": "response.create"} not in sent
        await handler._handle_tool_result(
            ToolNotification(
                id=call_id, tool_name="wave", is_idle_tool_call=False, status=ToolState.COMPLETED, result={"ok": True}
            )
        )

    assert sent.count({"type": "response.create"}) == 1
    assert sent[-1] == {"type": "response.create"}


@pytest.mark.asyncio
async def test_microphone_say_and_events_reach_the_session(make_handler: Callable[[str], GPTLiveHandler]) -> None:
    """Microphone audio is resampled to 16 kHz; spoken requests and events use Live's context commands."""
    connected = asyncio.Event()
    done = asyncio.Event()

    async def behavior(live: ServerConnection, received: list[dict[str, Any]]) -> None:
        await _start(live, received)
        connected.set()
        await _expect(live, received, "session.instructions.append")
        done.set()

    async with _fake_live(behavior) as (url, received):
        handler = make_handler(url)
        session = asyncio.create_task(handler._run_realtime_session())
        await asyncio.wait_for(connected.wait(), 5)
        await asyncio.wait_for(handler._connected_event.wait(), 5)

        await handler.receive((48000, np.ones((4800, 2), dtype=np.int16)))
        await handler.say("Tell them goodbye.")
        await handler._inject_system_event("A tag was placed.", {"instructions": "React briefly."})
        await asyncio.wait_for(done.wait(), 5)
        await handler.shutdown()
        await asyncio.wait_for(session, 5)

    audio = next(event for event in received if event["type"] == "session.input_audio.append")
    assert len(base64.b64decode(audio["audio"])) == 1600 * 2
    assert {"type": "session.commentary.append", "content": "Tell them goodbye.", "delegation_id": None} in received
    assert {
        "type": "session.instructions.append",
        "content": "A tag was placed.\nReact briefly.",
        "delegation_id": None,
    } in received


@pytest.mark.asyncio
async def test_reply_and_user_turn_are_delimited_by_the_audio_stream(
    make_handler: Callable[[str], GPTLiveHandler], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reply's first speech closes the user's turn; the reply ends after streamed silence, once played."""
    monkeypatch.setattr(gpt_mod, "REPLY_GAP_S", 0.05)
    handler = make_handler("ws://unused")
    movement = handler.deps.movement_manager
    watcher = asyncio.create_task(handler._watch_turns())
    try:
        await handler._handle_event({"type": "session.input_transcript.delta", "delta": "Wake"})
        await handler._handle_event({"type": "session.input_transcript.delta", "delta": " up!"})
        await handler._handle_event({"type": "session.output_audio.delta", "delta": _pcm_b64(1600)})
        await handler._handle_event({"type": "session.output_transcript.delta", "delta": "Good morning."})
        assert not handler._response_done_event.is_set()

        frames = _drain(handler)
        handler.playback_pending_frames = 0  # the speaker played them
        # GPT-Live keeps streaming: silence between replies is neither played nor keeps the reply open.
        for _ in range(4):
            await handler._handle_event({"type": "session.output_audio.delta", "delta": _pcm_b64(1600, silent=True)})
            await asyncio.sleep(0.05)
        handler.playback_pending_frames = 0
        await asyncio.sleep(0.2)
        for _ in range(3):
            await handler._handle_event({"type": "session.output_audio.delta", "delta": _pcm_b64(1600, silent=True)})
    finally:
        watcher.cancel()

    assert [message for message in _messages(frames) if message["role"] == "user"] == [
        {"role": "user", "content": "Wake up!"}
    ]
    audio = [item for item in frames if isinstance(item, tuple)]
    assert len(audio) == 1 and audio[0][0] == 16000 and audio[0][1].shape == (1, 1600)
    after_reply = _drain(handler)
    assert _messages(after_reply) == [{"role": "assistant", "content": "Good morning."}]
    assert len([item for item in after_reply if isinstance(item, tuple)]) <= 1  # only silence inside the gap
    assert movement.set_speaking.call_args_list == [call(True), call(False)]
    assert handler._response_done_event.is_set()


class _TalkingOver:
    """Local VAD that hears someone talking over the robot."""

    barge_in_candidate = True
    speech_probability = 0.9

    def process(self, _audio: Any, _rate: int, *, detect_barge_in: bool = False) -> bool:
        return True

    def reset(self) -> None:
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize(("seconds_since_output", "flushed"), [(1.0, True), (0.0, False)])
async def test_talking_over_drops_queued_speech_only_once_the_model_yields(
    make_handler: Callable[[str], GPTLiveHandler], seconds_since_output: float, flushed: bool
) -> None:
    """While the model still streams, talking over it only ducks playback; once it stops, the queue is stale."""
    handler = make_handler("ws://unused")
    handler._local_vad = _TalkingOver()  # type: ignore[assignment]
    handler.paced_playback = True
    handler._replying = True
    handler.playback_pending_frames = 3
    handler._last_output_at = time.monotonic() - seconds_since_output
    handler._clear_queue = AsyncMock()

    await handler.receive((16000, np.ones(512, dtype=np.int16)))

    assert handler._clear_queue.await_count == (1 if flushed else 0)
    assert handler.playback_gain == (1.0 if flushed else 0.25)


def test_bundled_personality_voices_map_to_gpt_live_voices(
    make_handler: Callable[[str], GPTLiveHandler], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A personality written for a Hugging Face voice speaks with a similar GPT-Live voice."""
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=None: "Eric")
    handler = make_handler("ws://unused")

    assert handler.get_current_voice() == "echo"


def test_resample_pcm16_changes_length_with_rate() -> None:
    """Resampling keeps duration and handles the identity case."""
    audio = np.arange(4800, dtype=np.int16)

    assert resample_pcm16(audio, 48000, 16000).shape == (1600,)
    assert resample_pcm16(audio, 16000, 16000) is audio


@pytest.mark.asyncio
async def test_console_reports_the_live_session_as_a_connected_backend(
    make_handler: Callable[[str], GPTLiveHandler],
) -> None:
    """conversation.status must say connected while a Live session is open: the phone waits for it."""
    from reachy_mini_gpt_live.console import LocalStream

    opened = asyncio.Event()
    release = asyncio.Event()

    async def behavior(live: ServerConnection, received: list[dict[str, Any]]) -> None:
        await _start(live, received)
        opened.set()
        await release.wait()
        await live.send(
            json.dumps({"type": "session.closed", "event_id": "e1", "reason": "close_requested", "usage": {}})
        )

    async with _fake_live(behavior) as (url, _received):
        handler = make_handler(url)
        stream = LocalStream(handler, SimpleNamespace(media=SimpleNamespace(audio=None, backend=None)))
        assert stream._backend_connected() is False

        session = asyncio.create_task(handler._run_realtime_session())
        try:
            await asyncio.wait_for(opened.wait(), 5)
            await asyncio.sleep(0.05)
            assert stream._backend_connected() is True
        finally:
            # Let the fake server finish even when the check fails, or it hangs.
            release.set()
        await asyncio.wait_for(session, 5)
        assert stream._backend_connected() is False
