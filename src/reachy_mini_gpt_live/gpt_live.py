"""GPT-Live backend: OpenAI's full-duplex voice model over its Live WebSocket.

GPT-Live listens and speaks at once and decides for itself when to talk, so
this handler streams the microphone continuously and has no turn commits or
response requests. Robot tools run through Responses delegation: the Live
model hands a task to a backend model, whose function calls arrive here
inside ``response.event`` envelopes and are answered with
``response.item.create`` plus ``response.create``.

The protocol has no end-of-speech or user-turn events. Output audio streams
continuously at real time, with exact digital silence between replies, so a
reply is delimited by a run of silent chunks and a user turn by a pause in
the input transcript.
"""

import json
import time
import base64
import random
import asyncio
import logging
from typing import Any, Final, Tuple
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from websockets.exceptions import ConnectionClosed, ConnectionClosedError
from websockets.asyncio.client import ClientConnection, connect

from reachy_mini_gpt_live.config import HF_VOICE_EQUIVALENTS, config
from reachy_mini_gpt_live.prompts import get_session_instructions, get_session_greeting_prompt
from reachy_mini_gpt_live.gestures import prepare_gesture_session
from reachy_mini_gpt_live.streaming import AdditionalOutputs, audio_to_int16
from reachy_mini_gpt_live.audio.local_vad import SileroVAD
from reachy_mini_gpt_live.tools.core_tools import ACCESSORY_PERSONALITY_TOOL_NAME, ToolSpec, get_tool_specs
from reachy_mini_gpt_live.huggingface_realtime import AUDIO_SEND_TIMEOUT_S, HuggingFaceRealtimeHandler
from reachy_mini_gpt_live.tools.background_tool_manager import ToolCallRoutine, ToolNotification


logger = logging.getLogger(__name__)

LiveEvent = dict[str, Any]

# A reply is over after this much digital silence, once it has played out. Pauses inside speech are not silent.
REPLY_GAP_S: Final[float] = 0.6
# A user turn is over once its transcript has stopped growing for this long, or when a reply starts.
USER_TURN_GAP_S: Final[float] = 1.2
# Someone talking over queued speech after the model fell silent means it yielded: the queue is stale.
YIELD_GAP_S: Final[float] = 0.35
_WATCH_INTERVAL_S: Final[float] = 0.1
_SESSION_START_TIMEOUT_S: Final[float] = 15.0
_CLOSE_TIMEOUT_S: Final[float] = 3.0
_MAX_CONNECT_ATTEMPTS: Final[int] = 3
_SENTENCE_ENDS: Final[tuple[str, ...]] = (".", "!", "?", "…")
# Sessions the server ends on its own; the app reopens them while it runs.
_REOPEN_REASONS: Final[frozenset[str]] = frozenset({"expired", "connection_lost"})
# A key for delegation events the server could not correlate.
_UNCORRELATED: Final[str] = ""

_BACKEND_PROMPT = (
    "You control the body of Reachy Mini, a small expressive robot, on behalf of its voice. "
    "The voice hands you tasks from the conversation. Carry each one out with the tools, "
    "then answer with one short plain sentence saying what happened, for the voice to relay. "
    "Never invent a tool result. If no tool fits the task, say so briefly."
)


def _one_line(text: str) -> str:
    return " ".join(text.split())


def frontend_delegation_policy(tool_specs: list[ToolSpec]) -> str:
    """Return the Live prompt section that lists what the backend can do and when to delegate."""
    if not tool_specs:
        return ""
    capabilities = "\n".join(f"- {spec['name']}: {_one_line(spec['description'])}" for spec in tool_specs)
    return (
        "# Body and actions\n"
        "You have a robot body, but you cannot move, look, remember or check anything yourself. "
        "Delegate every request that needs one of the capabilities below to the backend, and delegate "
        "on your own when a movement or expression would make the conversation livelier. "
        "Never say an action happened before the backend reports it, and never guess its result. "
        "Keep talking naturally while it works.\n"
        f"Backend capabilities:\n{capabilities}"
    )


def backend_tools(tool_specs: list[ToolSpec]) -> list[dict[str, Any]]:
    """Convert app tool specs to Responses function tools."""
    return [
        {
            "type": "function",
            "name": spec["name"],
            "description": spec["description"],
            "parameters": spec["parameters"],
        }
        for spec in tool_specs
    ]


def resample_pcm16(audio: NDArray[np.int16], source_rate: int, target_rate: int) -> NDArray[np.int16]:
    """Linearly resample mono PCM16 audio."""
    if source_rate == target_rate or audio.size == 0:
        return audio
    target_length = max(1, round(audio.size * target_rate / source_rate))
    positions = np.linspace(0, audio.size - 1, target_length)
    resampled = np.interp(positions, np.arange(audio.size), audio.astype(np.float32))
    return np.clip(np.round(resampled), -32768, 32767).astype(np.int16)


class GPTLiveHandler(HuggingFaceRealtimeHandler):
    """Conversation handler for OpenAI's GPT-Live speech-to-speech model.

    It reuses the shared conversation loop's gestures, local speech detection,
    personality and NFC flows, and replaces the transport.
    """

    SAMPLE_RATE = 16000  # GPT-Live accepts 16 kHz PCM, the robot microphone's own rate

    _live: ClientConnection | None = None
    _watcher: asyncio.Task[None] | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the handler."""
        super().__init__(*args, **kwargs)
        self._replying = False
        self._last_output_at = 0.0
        self._assistant_text = ""
        self._sentence = ""
        self._user_text = ""
        self._user_turn = 0
        self._last_input_at = 0.0
        self._closed_reason: str | None = None
        # Function calls a delegated backend response made, by delegation, until their results are sent.
        self._delegation_calls: dict[str, set[str]] = {}
        self._call_delegations: dict[str, str] = {}
        # Delegations whose backend response finished with function calls and waits for their results.
        self._awaiting_results: set[str] = set()
        self._background_sends: set[asyncio.Task[bool]] = set()
        self._stopping = False

    # ── Session lifecycle ────────────────────────────────────────────────────

    def _resolve_backend_voice(self, voice: str | None, *, source: str, fallback: str | None = None) -> str | None:
        """Resolve a voice, translating the Hugging Face voices bundled personalities name."""
        translated = HF_VOICE_EQUIVALENTS.get((voice or "").strip().lower(), voice)
        return super()._resolve_backend_voice(translated, source=source, fallback=fallback)

    def _is_connected(self) -> bool:
        """Return whether a Live session is open."""
        return self._live is not None

    async def start_up(self) -> None:
        """Open the Live session, reopening it after restarts and transient drops."""
        if not (config.OPENAI_API_KEY or "").strip():
            raise RuntimeError("OPENAI_API_KEY is not set: add it to this app's .env")
        if config.LOCAL_VAD_ENABLED:
            try:
                self._local_vad = await asyncio.to_thread(SileroVAD)
            except Exception as exc:
                logger.warning("Local VAD unavailable; barge-in disabled: %s", exc)
                self.paced_playback = False
        if config.GESTURES_ENABLED:
            await asyncio.to_thread(prepare_gesture_session)

        self._session_restart_requested = False
        self._stopping = False
        attempt = 1
        while True:
            try:
                await self._run_realtime_session()
            except ConnectionClosedError as exc:
                if self._stopping:
                    return
                if not self._session_restart_requested:
                    logger.warning(
                        "GPT-Live closed unexpectedly (attempt %d/%d): %s", attempt, _MAX_CONNECT_ATTEMPTS, exc
                    )
                    if attempt >= _MAX_CONNECT_ATTEMPTS:
                        raise
                    delay = 2 ** (attempt - 1) + random.uniform(0, 0.5)
                    attempt += 1
                    logger.info("Retrying in %.1f seconds...", delay)
                    await asyncio.sleep(delay)
                    continue
            finally:
                self._live = None
                self._connected_event.clear()
            if not self._session_restart_requested:
                return
            self._session_restart_requested = False
            attempt = 1

    def _session_config(self, tool_specs: list[ToolSpec]) -> LiveEvent:
        profile_instructions = get_session_instructions(self.instance_path)
        policy = frontend_delegation_policy(tool_specs)
        session: LiveEvent = {
            "model": config.GPT_LIVE_MODEL,
            "instructions": f"{profile_instructions}\n\n{policy}" if policy else profile_instructions,
            "audio": {
                "format": {"type": "audio/pcm", "rate": self.SAMPLE_RATE},
                "output": {"voice": self.get_current_voice()},
            },
            "delegation": {
                "type": "responses",
                "responses": {
                    "model": config.GPT_LIVE_BACKEND_MODEL,
                    "instructions": f"{_BACKEND_PROMPT}\n\nThe robot's personality, for context:\n{profile_instructions}",
                    "tools": backend_tools(tool_specs),
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                },
            },
        }
        greeting = get_session_greeting_prompt().strip()
        if greeting and not self._startup_greeting_sent:
            session["input"] = [
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": greeting}]}
            ]
        return session

    async def _run_realtime_session(self) -> None:
        """Open one Live session and handle its events until it closes."""
        tool_specs = get_tool_specs()
        logger.info("Tools to be used in conversation: %s", [tool["name"] for tool in tool_specs])
        session = self._session_config(tool_specs)
        headers = {"Authorization": f"Bearer {(config.OPENAI_API_KEY or '').strip()}"}
        async with connect(config.GPT_LIVE_URL, additional_headers=headers, max_size=None) as live:
            await live.send(json.dumps({"type": "session.start", "session": session}))
            started = await asyncio.wait_for(self._wait_for_session_start(live), _SESSION_START_TIMEOUT_S)
            logger.info(
                "GPT-Live session %s started with model=%s voice=%s profile=%r",
                started.get("id", "<unknown>"),
                config.GPT_LIVE_MODEL,
                self.get_current_voice(),
                config.REACHY_MINI_CUSTOM_PROFILE,
            )

            # A reopened session continues the conversation instead of greeting again.
            self._startup_greeting_sent = True
            self._reset_session_state()
            self._live = live
            self._connected_event.set()
            self.tool_manager.start_up(tool_callbacks=[self._handle_tool_result])
            self._watcher = asyncio.create_task(self._watch_turns(), name="gpt-live-turns")
            try:
                async for message in live:
                    await self._handle_event(json.loads(message))
            except ConnectionClosedError:
                if self._closed_reason is None:
                    raise
                logger.debug("GPT-Live dropped the socket after closing the session")
            finally:
                self._live = None
                self._watcher.cancel()
                self._watcher = None
                if self._replying:
                    self._end_reply()
                self._reset_listening()
                await self.tool_manager.shutdown()
            if self._closed_reason in _REOPEN_REASONS and self._closed_reason is not None:
                logger.info("GPT-Live session ended (%s); reopening it", self._closed_reason)
                self._session_restart_requested = True

    @staticmethod
    async def _wait_for_session_start(live: ClientConnection) -> LiveEvent:
        async for message in live:
            event = json.loads(message)
            if event.get("type") == "session.started":
                started: LiveEvent = event.get("session") or {}
                return started
            if event.get("type") == "error":
                raise RuntimeError(f"GPT-Live refused the session: {_describe_error(event)}")
            logger.debug("GPT-Live event before session.started: %s", event.get("type"))
        raise ConnectionClosedError(None, None)

    def _reset_session_state(self) -> None:
        self._closed_reason = None
        self._replying = False
        self._assistant_text = ""
        self._sentence = ""
        self._user_text = ""
        self._playback_interrupted = False
        self._nfc_transition = False
        self._nfc_speech_done_event.set()
        self._delegation_calls.clear()
        self._call_delegations.clear()
        self._awaiting_results.clear()
        self._in_flight_tool_calls.clear()
        self._response_done_event.set()

    async def _send(self, event: LiveEvent) -> bool:
        """Send one client event; return whether it went out."""
        live = self._live
        if live is None:
            logger.debug("No GPT-Live session; dropped %s", event.get("type"))
            return False
        try:
            await live.send(json.dumps(event))
        except ConnectionClosed as exc:
            logger.warning("GPT-Live closed while sending %s: %s", event.get("type"), exc)
            return False
        return True

    async def _close_live(self) -> None:
        """Ask the server to finalize the session, then close the socket."""
        live = self._live
        if live is None:
            return
        await self._send({"type": "session.close"})
        try:
            await asyncio.wait_for(live.wait_closed(), _CLOSE_TIMEOUT_S)
        except asyncio.TimeoutError:
            logger.warning("GPT-Live did not close within %.0f s; closing the socket", _CLOSE_TIMEOUT_S)
            await live.close()

    async def _restart_session(self) -> None:
        """Close the session; start_up reopens it with the current personality, voice and memory."""
        if self._live is None:
            return
        await self._interrupt_playback()
        while not self.output_queue.empty():
            self.output_queue.get_nowait()
        self._session_restart_requested = True
        self._connected_event.clear()
        await self._close_live()
        try:
            await asyncio.wait_for(self._connected_event.wait(), timeout=_SESSION_START_TIMEOUT_S)
            logger.info("GPT-Live session restarted")
        except asyncio.TimeoutError:
            logger.warning("GPT-Live restart is taking a while; continuing in the background")

    async def shutdown(self) -> None:
        """Close the Live session and stop the handler."""
        self._stopping = True
        self._session_restart_requested = False
        await self._close_live()
        await super().shutdown()

    # ── Server events ────────────────────────────────────────────────────────

    async def _handle_event(self, event: LiveEvent) -> None:
        kind = event.get("type")
        if kind == "session.output_audio.delta":
            self._on_output_audio(str(event.get("delta") or ""))
        elif kind == "session.output_transcript.delta":
            self._on_output_transcript(str(event.get("delta") or ""))
        elif kind == "session.input_transcript.delta":
            self._on_input_transcript(str(event.get("delta") or ""))
        elif kind == "session.delegation.created":
            delegation = event.get("delegation") or {}
            self._mark_activity("delegation_created")
            logger.info("GPT-Live delegated a task to %s (id=%s)", delegation.get("target"), delegation.get("id"))
        elif kind == "response.event":
            await self._on_backend_event(event.get("delegation_id") or _UNCORRELATED, event.get("event") or {})
        elif kind == "session.closed":
            self._closed_reason = event.get("reason")
            logger.info("GPT-Live session closed (%s); usage %s", self._closed_reason, event.get("usage"))
        elif kind == "error":
            message = _describe_error(event)
            logger.error("GPT-Live error: %s", message)
            self.output_queue.put_nowait(AdditionalOutputs({"role": "assistant", "content": f"[error] {message}"}))
        elif kind == "info":
            logger.info("GPT-Live notice [%s]: %s", event.get("code"), event.get("message"))
        else:
            logger.debug("GPT-Live event: %s", kind)

    def _on_output_audio(self, delta: str) -> None:
        pcm = np.frombuffer(base64.b64decode(delta), dtype=np.int16).reshape(1, -1)
        if pcm.size == 0:
            return
        now = time.monotonic()
        if pcm.any():
            self._last_output_at = now
            if not self._replying:
                self._begin_reply()
            self._mark_activity("assistant_audio_delta")
        elif not self._replying or now - self._last_output_at >= REPLY_GAP_S:
            return  # the silence streamed between replies is not played
        if self._nfc_transition:
            if self._nfc_speech_start_time is None:
                self._nfc_speech_start_time = asyncio.get_running_loop().time()
            self._nfc_speech_samples += pcm.shape[1]
        self._last_speech_samples += pcm.shape[1]
        self._reply_audio_ends_at = max(now, self._reply_audio_ends_at) + pcm.size / self.SAMPLE_RATE
        self.playback_frame_epochs[id(pcm)] = self.playback_epoch
        self.playback_pending_frames += 1
        self.output_queue.put_nowait((self.SAMPLE_RATE, pcm))

    def _begin_reply(self) -> None:
        self._replying = True
        self._playback_interrupted = False
        self._response_done_event.clear()
        self._last_speech_start_time = asyncio.get_running_loop().time()
        self._last_speech_samples = 0
        self._finish_user_turn()
        self.deps.movement_manager.set_speaking(True)
        if config.GPT_LIVE_MUTE_WHILE_SPEAKING:
            self._send_soon({"type": "session.input_audio.mute"})

    def _end_reply(self) -> None:
        self._replying = False
        self.deps.movement_manager.set_speaking(False)
        transcript = self._assistant_text.strip()
        self._assistant_text = ""
        self._sentence = ""
        if transcript:
            self._mark_activity("assistant_transcript_done")
            self.output_queue.put_nowait(AdditionalOutputs({"role": "assistant", "content": transcript}))
            self._emit_transcript("assistant", transcript, True)
        self._response_done_event.set()
        self._start_loading_gestures()
        if self._nfc_transition and not self._nfc_speech_done_event.is_set():
            self._nfc_speech_done_event.set()
            logger.info("NFC transition: welcome speech done, switch can proceed")
        if config.GPT_LIVE_MUTE_WHILE_SPEAKING:
            self._send_soon({"type": "session.input_audio.unmute"})

    def _send_soon(self, event: LiveEvent) -> None:
        task = asyncio.create_task(self._send(event))
        self._background_sends.add(task)
        task.add_done_callback(self._background_sends.discard)
        task.add_done_callback(_log_task_failure)

    def _on_output_transcript(self, delta: str) -> None:
        if not delta:
            return
        self._assistant_text += delta
        self._sentence += delta
        if not self._sentence.rstrip().endswith(_SENTENCE_ENDS):
            return
        sentence = self._sentence.strip()
        self._sentence = ""
        # A reply that moves the robot through a tool gets no gesture on top.
        if not self._call_delegations:
            self._play_gesture(sentence, "say", delay=max(0.0, self._reply_audio_ends_at - time.monotonic()))

    def _on_input_transcript(self, delta: str) -> None:
        if not delta:
            return
        self._mark_activity("user_transcription_delta")
        self._user_text += delta
        self._last_input_at = time.monotonic()
        item_id = f"turn-{self._user_turn}"
        transcript = self.input_transcript_chunks_by_item
        self._record_partial_transcript_delta(transcript, item_id, delta)
        if self.partial_transcript_task is not None:
            self.partial_transcript_task.cancel()
        self.partial_transcript_task = asyncio.create_task(
            self._emit_debounced_partial(self._user_text.strip(), item_id, len(transcript.deltas) - 1)
        )

    def _finish_user_turn(self) -> None:
        transcript = self._user_text.strip()
        self._user_text = ""
        self._user_turn += 1
        if self.partial_transcript_task is not None:
            self.partial_transcript_task.cancel()
            self.partial_transcript_task = None
        if not transcript:
            return
        self.output_queue.put_nowait(AdditionalOutputs({"role": "user", "content": transcript}))
        self._emit_transcript("user", transcript, True)
        self._turn_had_reaction = False
        self._play_gesture(transcript, "react")

    async def _watch_turns(self) -> None:
        """End replies and user turns that the protocol leaves open."""
        while True:
            await asyncio.sleep(_WATCH_INTERVAL_S)
            now = time.monotonic()
            if (
                self._replying
                and now - self._last_output_at >= REPLY_GAP_S
                and self.playback_pending_frames == 0
                and now >= self.playback_until
            ):
                self._end_reply()
            if self._user_text and not self._replying and now - self._last_input_at >= USER_TURN_GAP_S:
                self._finish_user_turn()

    # ── Delegated tools ──────────────────────────────────────────────────────

    async def _on_backend_event(self, delegation_id: str, backend_event: LiveEvent) -> None:
        kind = backend_event.get("type")
        if kind == "response.output_item.done":
            item = backend_event.get("item") or {}
            if item.get("type") == "function_call":
                await self._start_function_call(delegation_id, item)
        elif kind == "response.completed":
            if delegation_id in self._delegation_calls:
                self._awaiting_results.add(delegation_id)
                await self._continue_when_ready(delegation_id)
        elif kind in ("response.failed", "response.incomplete"):
            response = backend_event.get("response") or {}
            logger.warning(
                "Delegated task %s ended as %s: %s",
                delegation_id,
                kind,
                response.get("error") or response.get("incomplete_details"),
            )
        elif kind == "error":
            logger.error("Delegated task %s failed: %s", delegation_id, _describe_error(backend_event))

    async def _start_function_call(self, delegation_id: str, item: LiveEvent) -> None:
        tool_name = item.get("name")
        arguments = item.get("arguments")
        call_id = item.get("call_id")
        if not isinstance(tool_name, str) or not isinstance(arguments, str) or not isinstance(call_id, str):
            logger.error("Invalid delegated function call: %s", item)
            return
        logger.info("Tool call received — tool_name=%r, call_id=%s, args=%s", tool_name, call_id, arguments)
        self._mark_activity("tool_call_received")
        self._cancel_gesture()
        self._delegation_calls.setdefault(delegation_id, set()).add(call_id)
        self._call_delegations[call_id] = delegation_id
        self._in_flight_tool_calls.add(call_id)
        background_tool = await self.tool_manager.start_tool(
            call_id=call_id,
            tool_call_routine=ToolCallRoutine(tool_name=tool_name, args_json_str=arguments, deps=self.deps),
            is_idle_tool_call=False,
        )
        self.output_queue.put_nowait(
            AdditionalOutputs(
                {
                    "role": "assistant",
                    "content": f"🛠️ Used tool {tool_name} with args {arguments}. Tool ID: {background_tool.tool_id}",
                }
            )
        )

    async def _handle_tool_result(self, completed_tool: ToolNotification) -> None:
        """Return a finished tool's result to the backend that asked for it."""
        if completed_tool.error is not None:
            logger.error(
                "Tool '%s' (id=%s) failed: %s", completed_tool.tool_name, completed_tool.id, completed_tool.error
            )
            tool_result: dict[str, Any] = {"error": completed_tool.error}
        elif completed_tool.result is not None:
            tool_result = completed_tool.result
            logger.info("Tool '%s' (id=%s) executed successfully.", completed_tool.tool_name, completed_tool.id)
        else:
            logger.warning("Tool '%s' (id=%s) returned nothing", completed_tool.tool_name, completed_tool.id)
            tool_result = {"error": "No result returned from tool execution"}
        result_for_model = self._sanitize_tool_result_for_model(completed_tool.tool_name, tool_result)
        self.output_queue.put_nowait(AdditionalOutputs({"role": "assistant", "content": json.dumps(result_for_model)}))

        call_id = completed_tool.id
        self._in_flight_tool_calls.discard(call_id)
        delegation_id = self._call_delegations.pop(call_id, None)
        if delegation_id is None:
            return  # an idle tool, run locally without the model
        self._mark_activity("tool_result_ready")
        await self._send(
            {
                "type": "response.item.create",
                "item": {"type": "function_call_output", "call_id": call_id, "output": json.dumps(result_for_model)},
            }
        )
        b64_image = tool_result.get("b64_im")
        if completed_tool.tool_name == "camera" and isinstance(b64_image, str):
            await self._send(
                {
                    "type": "response.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64_image}"}],
                    },
                }
            )
            logger.info("Added camera image to the delegated task")
        if (
            completed_tool.tool_name == ACCESSORY_PERSONALITY_TOOL_NAME
            and tool_result.get("status") == "waiting_for_tag"
        ):
            if self._nfc_retry_task is not None and not self._nfc_retry_task.done():
                self._nfc_retry_task.cancel()
            self._nfc_retry_task = asyncio.create_task(self._nfc_retry_loop())

        calls = self._delegation_calls.get(delegation_id)
        if calls is not None:
            calls.discard(call_id)
        await self._continue_when_ready(delegation_id)

    async def _continue_when_ready(self, delegation_id: str) -> None:
        """Resume a backend response once it has finished and every one of its function calls has a result."""
        if delegation_id not in self._awaiting_results or self._delegation_calls.get(delegation_id):
            return
        self._awaiting_results.discard(delegation_id)
        self._delegation_calls.pop(delegation_id, None)
        await self._send({"type": "response.create"})

    # ── Conversation controls ────────────────────────────────────────────────

    async def say(self, text: str) -> None:
        """Have the model voice ``text`` now, in its own words."""
        text = (text or "").strip()
        if not text:
            raise ValueError("say: empty text")
        if self._live is None:
            raise RuntimeError("say: no active session")
        await self._send({"type": "session.commentary.append", "content": text, "delegation_id": None})
        self._mark_activity("say")

    async def _inject_system_event(self, text: str, response: dict[str, Any] | None = None) -> None:
        """Tell the model about an event as a developer instruction; it decides how to respond."""
        if self._live is None:
            logger.debug("Event skipped, no active session: %s", text)
            return
        guidance = (response or {}).get("instructions")
        content = f"{text}\n{guidance}" if guidance else text
        await self._send({"type": "session.instructions.append", "content": content, "delegation_id": None})

    async def change_voice(self, voice: str) -> str:
        """Change the voice; a live session restarts, since its voice is fixed at startup."""
        default_voice = self.get_current_voice()
        resolved_voice = (
            self._resolve_backend_voice(voice, source="requested voice", fallback=default_voice) or default_voice
        )
        self._voice_override = resolved_voice
        if self._live is None:
            return "Voice changed. Will take effect on next connection."
        await self._restart_session()
        return f"Voice changed to {resolved_voice}."

    async def refresh_instructions(self) -> bool:
        """Restart a live session so it picks up rebuilt instructions; they are fixed at startup."""
        if self._live is None:
            return False
        await self._restart_session()
        logger.info("Restarted the session to refresh its instructions")
        return True

    async def refresh_tools(self) -> bool:
        """Give the live session's backend the current tools and tell the voice about them."""
        if self._live is None:
            return False
        tool_specs = get_tool_specs()
        updated = await self._send(
            {
                "type": "session.update",
                "session": {"delegation": {"type": "responses", "responses": {"tools": backend_tools(tool_specs)}}},
            }
        )
        names = ", ".join(spec["name"] for spec in tool_specs) or "none"
        await self._send(
            {
                "type": "session.instructions.append",
                "content": f"The backend's capabilities changed. It can now do: {names}.",
                "delegation_id": None,
            }
        )
        logger.info("Refreshed session tools: %s", names)
        return updated

    async def apply_personality(self, profile: str | None, on_applied: Callable[[], None] | None = None) -> str:
        """Apply a personality, restarting a live session: instructions and voice are fixed at startup."""
        message = await super().apply_personality(profile, on_applied)
        if self._live is None or message.startswith("Failed"):
            return message
        try:
            await self._restart_session()
        except (ConnectionClosed, OSError) as exc:
            logger.warning("Failed to restart the session after applying the personality: %s", exc)
            return "Applied personality. Will take effect on next connection."
        return "Applied personality and restarted the GPT-Live session."

    # ── Microphone ───────────────────────────────────────────────────────────

    async def receive(self, frame: Tuple[int, NDArray[np.int16]]) -> None:
        """Stream a microphone frame to the session and run local speech detection on it."""
        sample_rate, audio_frame = frame
        if audio_frame.size == 0 or self._finishing_speech:
            return
        if audio_frame.ndim == 2:
            if audio_frame.shape[1] > audio_frame.shape[0]:
                audio_frame = audio_frame.T
            if audio_frame.shape[1] > 1:
                audio_frame = audio_frame[:, 0]
        audio_frame = audio_to_int16(audio_frame).reshape(-1)

        live = self._live
        if live is not None:
            pcm = resample_pcm16(audio_frame, sample_rate, self.SAMPLE_RATE)
            event = {"type": "session.input_audio.append", "audio": base64.b64encode(pcm.tobytes()).decode("ascii")}
            try:
                await asyncio.wait_for(live.send(json.dumps(event)), AUDIO_SEND_TIMEOUT_S)
            except TimeoutError:
                logger.warning("GPT-Live audio send stuck for %.0f s; dropping the connection", AUDIO_SEND_TIMEOUT_S)
                live.transport.abort()
            except ConnectionClosed as exc:
                logger.debug("Dropping audio frame: session closing (%s)", exc)

        detector = self._local_vad
        if detector is None:
            return
        if self._local_speech_timeout is not None:
            self._local_speech_timeout.cancel()
            self._local_speech_timeout = None
        received_at = time.monotonic()
        if self._local_audio_at is not None and received_at - self._local_audio_at > 0.5:
            detector.reset()
        self._local_audio_at = received_at
        playing = self.playback_pending_frames > 0 or self.playback_until > received_at
        detect_barge_in = self.paced_playback and self._replying and not self._playback_interrupted and playing
        try:
            local_speech = detector.process(audio_frame, sample_rate, detect_barge_in=detect_barge_in)
        except Exception as exc:
            logger.warning("Local VAD failed; barge-in disabled: %s", exc)
            self._local_vad = None
            self.paced_playback = False
            self._set_listening(local=False)
            return
        self._set_listening(local=local_speech)
        talked_over = detect_barge_in and detector.barge_in_candidate
        if self.paced_playback and not self._playback_interrupted:
            self.playback_gain = 0.25 if talked_over else 1.0
        self._report_vad()
        if talked_over and received_at - self._last_output_at >= YIELD_GAP_S:
            logger.debug("Model yielded to the user; dropping queued speech")
            await self._interrupt_playback()
        if local_speech:
            # Muting or losing the microphone must not leave a stale local vote.
            self._local_speech_timeout = asyncio.get_running_loop().call_later(
                0.5, lambda: self._set_listening(local=False)
            )


def _describe_error(event: LiveEvent) -> str:
    error = event.get("error") or {}
    if not isinstance(error, dict):
        return str(error)
    code = error.get("code") or error.get("type") or "error"
    return f"[{code}] {error.get('message', 'unknown error')}"


def _log_task_failure(task: "asyncio.Task[bool]") -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.warning("GPT-Live background send failed: %s", task.exception())
