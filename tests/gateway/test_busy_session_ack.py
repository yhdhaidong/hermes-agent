"""Tests for busy-session acknowledgment when user sends messages during active agent runs.

Verifies that users get an immediate status response instead of total silence
when the agent is working on a task. See PR fix for the @Lonely__MH report.
"""
import time
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest

from gateway.platforms.base import (
    Platform,
    SessionSource,
    build_session_key,
)
from gateway.platforms.event import MessageEvent, MessageType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_event(text="hello", chat_id="123", platform_val="telegram"):
    """Build a minimal MessageEvent."""
    source = SessionSource(
        platform=MagicMock(value=platform_val),
        chat_id=chat_id,
        chat_type="private",
        user_id="user1",
    )
    evt = MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=source,
        message_id="msg1",
    )
    return evt


def _make_runner():
    """Build a minimal GatewayRunner-like object for testing."""
    from gateway.run import GatewayRunner, _AGENT_PENDING_SENTINEL

    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._draining = False
    runner._busy_text_mode = "interrupt"
    runner.adapters = {}
    runner.config = MagicMock()
    runner.config.group_sessions_per_user = True
    runner.config.thread_sessions_per_user = False
    runner.session_store = None
    runner.hooks = MagicMock()
    runner.hooks.emit = AsyncMock()
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = True
    runner._is_user_authorized = lambda _source: True
    return runner, _AGENT_PENDING_SENTINEL


def _make_adapter(platform_val="telegram"):
    """Build a minimal adapter mock."""
    adapter = MagicMock()
    adapter._pending_messages = {}
    adapter._send_with_retry = AsyncMock()
    adapter.config = MagicMock()
    adapter.config.extra = {}
    adapter.platform = MagicMock(value=platform_val)
    adapter._text_debounce = {}
    adapter._busy_text_debounce_seconds = 0.6
    return adapter


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBusySessionAck:
    """User sends a message while agent is running — should get acknowledgment."""

    @pytest.mark.asyncio
    async def test_busy_ack_is_not_sent_to_a_bot_peer(self):
        """Regression for #137027: runtime acknowledgements must not restart bot loops."""
        from gateway.run import GatewayRunner

        runner, _sentinel = _make_runner()
        event = _make_event()
        event.source.is_bot = True
        adapter = _make_adapter()

        await GatewayRunner._send_busy_ack_reply(runner, event, adapter, "⚡ Interrupting current task")

        adapter._send_with_retry.assert_not_awaited()


    @pytest.mark.asyncio
    async def test_telegram_grace_followups_respect_queue_fifo(self, monkeypatch):
        """Rapid Telegram text follow-ups in queue mode must not merge."""
        from gateway.run import GatewayRunner

        monkeypatch.setenv("HERMES_TELEGRAM_FOLLOWUP_GRACE_SECONDS", "3.0")

        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "queue"
        adapter = _make_adapter()

        source = SessionSource(
            platform=Platform.TELEGRAM,
            chat_id="123",
            chat_type="dm",
            user_id="user1",
        )
        sk = build_session_key(source)
        runner.adapters[source.platform] = adapter

        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "seconds_since_activity": 0.0,
        }
        runner._running_agents[sk] = agent
        runner._session_state(sk).turn.started_ts = time.time()

        events = [
            MessageEvent(
                text=text,
                message_type=MessageType.TEXT,
                source=source,
                message_id=f"m-{idx}",
            )
            for idx, text in enumerate(("first", "second", "third"), start=1)
        ]

        for event in events:
            result = await GatewayRunner._handle_message(runner, event)
            assert result is None

        assert adapter._pending_messages[sk].text == "first"
        assert [event.text for event in runner._session_state(sk).conversation.queued_events] == [
            "second",
            "third",
        ]
        agent.interrupt.assert_not_called()

    @pytest.mark.asyncio
    async def test_sends_ack_when_agent_running(self):
        """First message during busy session should get a status ack."""
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="Are you working?")
        sk = build_session_key(event.source)

        # Simulate running agent
        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "api_call_count": 21,
            "max_iterations": 60,
            "current_tool": "terminal",
            "last_activity_ts": time.time(),
            "last_activity_desc": "terminal",
            "seconds_since_activity": 1.0,
        }
        runner._running_agents[sk] = agent
        runner._session_state(sk).turn.started_ts = time.time() - 600  # 10 min ago
        runner.adapters[event.source.platform] = adapter

        result = await runner._handle_active_session_busy_message(event, sk)

        assert result is True  # handled
        # Verify ack was sent
        adapter._send_with_retry.assert_called_once()
        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content") or call_kwargs[1].get("content", "")
        if not content and call_kwargs.args:
            # positional args
            content = str(call_kwargs)
        assert "Interrupting" in content or "respond" in content
        assert "/stop" not in content  # no need — we ARE interrupting

        # Verify agent interrupt was called
        agent.interrupt.assert_called_once_with("Are you working?")


    @pytest.mark.asyncio
    async def test_steer_mode_calls_agent_steer_no_interrupt_no_queue(self, monkeypatch):
        """busy_input_mode='steer' injects via agent.steer() and skips queueing."""
        import gateway.run as _gr

        monkeypatch.delenv("HERMES_GATEWAY_BUSY_STEER_ACK_ENABLED", raising=False)
        monkeypatch.setattr(_gr, "_load_gateway_config", dict)
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "steer"
        adapter = _make_adapter()

        event = _make_event(text="also check the tests")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        agent.steer = MagicMock(return_value=True)
        runner._running_agents[sk] = agent

        with patch("gateway.platforms.base.merge_pending_message_event") as mock_merge:
            await runner._handle_active_session_busy_message(event, sk)

        # VERIFY: Agent was steered, NOT interrupted
        agent.steer.assert_called_once()
        injected = agent.steer.call_args.args[0]
        assert injected.endswith("also check the tests")
        assert '"chat_id": "123"' in injected
        agent.interrupt.assert_not_called()

        # VERIFY: No queueing — successful steer must NOT replay as next turn
        mock_merge.assert_not_called()

        # VERIFY: Ack mentions steer wording
        adapter._send_with_retry.assert_called_once()
        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content") or call_kwargs[1].get("content", "")
        assert "Steered" in content or "steer" in content.lower()
        assert "Interrupting" not in content

    @pytest.mark.asyncio
    async def test_steer_mode_transcribes_voice_before_injection(self, monkeypatch):
        """A busy voice follow-up is transcribed and steered, never queued."""
        import gateway.run as _gr

        monkeypatch.delenv("HERMES_GATEWAY_BUSY_STEER_ACK_ENABLED", raising=False)
        monkeypatch.setattr(_gr, "_load_gateway_config", dict)
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "steer"
        runner._should_echo_stt_transcripts = MagicMock(return_value=False)
        runner._enrich_message_with_transcription = AsyncMock(
            return_value=('"yönü teknik mimariye çevir"', ["yönü teknik mimariye çevir"])
        )
        adapter = _make_adapter()

        event = _make_event(text="")
        event.message_type = MessageType.VOICE
        event.media_urls = ["/tmp/follow-up.ogg"]
        event.media_types = ["audio/ogg"]
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        agent.steer = MagicMock(return_value=True)
        runner._running_agents[sk] = agent

        await runner._handle_active_session_busy_message(event, sk)

        runner._enrich_message_with_transcription.assert_awaited_once_with(
            "", ["/tmp/follow-up.ogg"], ANY
        )
        agent.steer.assert_called_once()
        injected = agent.steer.call_args.args[0]
        assert injected.endswith('"yönü teknik mimariye çevir"')
        assert '"chat_id": "123"' in injected
        agent.interrupt.assert_not_called()
        assert sk not in adapter._pending_messages
        content = adapter._send_with_retry.call_args.kwargs["content"]
        assert "Steered" in content
        assert "Queued" not in content


    @pytest.mark.asyncio
    async def test_steer_mode_falls_back_to_queue_when_agent_rejects(self):
        """If agent.steer() returns False, fall back to queue behavior."""
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "steer"
        adapter = _make_adapter()

        event = _make_event(text="empty or rejected")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        agent = MagicMock()
        agent.steer = MagicMock(return_value=False)  # rejected
        runner._running_agents[sk] = agent

        await runner._handle_active_session_busy_message(event, sk)

        agent.steer.assert_called_once()
        agent.interrupt.assert_not_called()
        # Fell back to queue semantics: event was stored for the next turn
        # via the FIFO path (each follow-up its own turn — no newline-merge
        # that would mash separate messages together, #43066).
        assert adapter._pending_messages.get(sk) is event

        # Ack uses queue-mode wording (not steer, not interrupt)
        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content") or call_kwargs[1].get("content", "")
        assert "Queued for the next turn" in content
        assert "Steered" not in content

    @pytest.mark.asyncio
    async def test_steer_mode_falls_back_to_queue_when_agent_pending(self):
        """If agent is still starting (sentinel), steer mode falls back to queue."""
        runner, sentinel = _make_runner()
        runner._busy_input_mode = "steer"
        adapter = _make_adapter()

        event = _make_event(text="arrived too early")
        sk = build_session_key(event.source)
        runner.adapters[event.source.platform] = adapter

        # Agent is still being set up — sentinel in place
        runner._running_agents[sk] = sentinel

        await runner._handle_active_session_busy_message(event, sk)

        # Event was queued instead of steered (FIFO path, #43066)
        assert adapter._pending_messages.get(sk) is event

        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content") or call_kwargs[1].get("content", "")
        assert "Queued for the next turn" in content

    @pytest.mark.asyncio
    async def test_interrupt_mode_text_followups_fifo_not_merged(self):
        """Two TEXT follow-ups during a busy turn (interrupt mode) must each
        get their OWN next-turn slot via FIFO — NOT newline-merged into one
        mashed-together turn (#43066 sub-bug 2). Before the fix the
        interrupt/steer-fallback path called merge_pending_message_event
        with merge_text=True, collapsing 'first' and 'second' into
        'first\\nsecond' and destroying message boundaries."""
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        # Both events must share the SAME platform object so they resolve to
        # the same adapter (a fresh MagicMock per event would not).
        shared_platform = Platform.TELEGRAM

        def _evt(text):
            src = SessionSource(
                platform=shared_platform, chat_id="123",
                chat_type="dm", user_id="user1",
            )
            return MessageEvent(text=text, message_type=MessageType.TEXT,
                                source=src, message_id=f"m-{text[:5]}")

        first = _evt("first message")
        second = _evt("second message")
        sk = build_session_key(first.source)
        runner.adapters[shared_platform] = adapter

        agent = MagicMock()
        agent._active_children = []  # real list → not demoted to queue
        runner._running_agents[sk] = agent

        await runner._handle_active_session_busy_message(first, sk)
        runner._session_state(sk).turn.busy_ack_ts = 0.0  # avoid the 30s ack-debounce early return
        await runner._handle_active_session_busy_message(second, sk)

        # First lands in the head slot; second goes to the FIFO overflow —
        # they are NOT merged into a single pending event.
        head = adapter._pending_messages.get(sk)
        assert head is first
        assert head.text == "first message"  # not "first message\nsecond message"
        overflow = runner._session_state(sk).conversation.queued_events
        assert [e.text for e in overflow] == ["second message"]



    @pytest.mark.asyncio
    async def test_status_detail_omits_denominator_for_unbounded_max_iterations(
        self, monkeypatch,
    ):
        """#102806: a top-level session's real max_iterations is sys.maxsize
        (unlimited — see AIAgent's default). The busy-ack must not print that
        literal sentinel as an iteration ceiling."""
        import sys

        import gateway.run as _gr

        monkeypatch.setattr(
            _gr,
            "_load_gateway_config",
            lambda: {"display": {"platforms": {"telegram": {"busy_ack_detail": True}}}},
        )
        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="yo")
        sk = build_session_key(event.source)

        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "api_call_count": 3,
            "max_iterations": sys.maxsize,
            "current_tool": "terminal",
            "last_activity_ts": time.time(),
            "last_activity_desc": "terminal",
            "seconds_since_activity": 0.5,
        }
        runner._running_agents[sk] = agent
        runner._session_state(sk).turn.started_ts = time.time() - 600
        runner.adapters[event.source.platform] = adapter

        await runner._handle_active_session_busy_message(event, sk)

        call_kwargs = adapter._send_with_retry.call_args
        content = call_kwargs.kwargs.get("content", "")
        assert content
        assert str(sys.maxsize) not in content


class TestBusySessionOnboardingHint:
    """First-touch hint appended to the busy-ack the first time it fires."""

    @pytest.mark.asyncio
    async def test_first_busy_ack_appends_interrupt_hint(self, tmp_path, monkeypatch):
        """First busy-while-running message gets an extra hint about /busy."""
        import gateway.run as _gr

        monkeypatch.setattr(_gr, "_hermes_home", tmp_path)
        # mark_seen imports utils.atomic_yaml_write; make sure it resolves
        # against a writable dir by pointing _hermes_home at tmp_path.
        monkeypatch.setattr(_gr, "_load_gateway_config", dict)

        runner, _sentinel = _make_runner()
        runner._busy_input_mode = "interrupt"
        adapter = _make_adapter()

        event = _make_event(text="ping")
        sk = build_session_key(event.source)

        agent = MagicMock()
        agent.get_activity_summary.return_value = {
            "api_call_count": 3, "max_iterations": 60,
            "current_tool": None, "last_activity_ts": time.time(),
            "last_activity_desc": "api", "seconds_since_activity": 0.1,
        }
        runner._running_agents[sk] = agent
        runner._session_state(sk).turn.started_ts = time.time() - 5
        runner.adapters[event.source.platform] = adapter

        await runner._handle_active_session_busy_message(event, sk)

        adapter._send_with_retry.assert_called_once()

        # The flag is now persisted to tmp_path/config.yaml
        import hermes_yaml as yaml
        cfg = yaml.safe_load((tmp_path / "config.yaml").read_text())
        assert cfg["onboarding"]["seen"]["busy_input_prompt"] is True


class TestLongRunningNotificationOwnership:
    """The long-running heartbeat must stop once its run no longer owns the
    session slot or the executor finished — otherwise a stale
    'running: delegate_task' bubble outlives the run that spawned it (#12029).
    """

    def test_notification_stops_after_session_ownership_moves(self):
        from gateway.run import GatewayRunner

        runner = object.__new__(GatewayRunner)
        runner._running_agents = {}

        original_agent = MagicMock()
        replacement_agent = MagicMock()
        runner._running_agents["sess"] = replacement_agent

        assert runner._should_emit_long_running_notification(
            "sess", original_agent, executor_task=None
        ) is False

    @pytest.mark.asyncio
    async def test_restart_during_heartbeat_edit_sends_no_fallback_bubble(self, monkeypatch):
        """The guard is rechecked after the awaited edit: a restart that begins while the edit is
        in flight must not be followed by a fresh "Working" send when that edit fails (#10990)."""
        import asyncio
        from types import SimpleNamespace
        from gateway.run import GatewayRunner
        from gateway.turn_context import TurnContext

        monkeypatch.setenv("HERMES_AGENT_NOTIFY_INTERVAL", "0.01")
        runner = object.__new__(GatewayRunner)
        runner._running_agents = {}
        runner._draining = runner._restart_requested = False
        adapter = MagicMock()
        first_send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="hb-1"))
        adapter.send = first_send

        async def _edit_then_restart(*a, **k):
            runner._restart_requested = True  # restart notice goes out while the edit is awaited
            return SimpleNamespace(success=False)

        adapter.edit_message = AsyncMock(side_effect=_edit_then_restart)
        runner._delivery_adapter_for = lambda source: adapter
        runner._agent_activity_summary = staticmethod(lambda agent: None)
        agent = MagicMock()
        runner._running_agents["sess"] = agent
        disp = MagicMock()
        disp._display_surface_mode.return_value = "on"
        disp.resolve_display_setting.return_value = False
        ctx = TurnContext(source=SimpleNamespace(chat_id="c", platform="telegram"), session_key="sess")
        ctx.agent_holder[0] = agent

        await asyncio.wait_for(runner._run_agent_notify_long_running(disp, ctx, [None]), 5)

        assert first_send.await_count == 1  # the original heartbeat only
        adapter.edit_message.assert_awaited_once()

    @pytest.mark.parametrize("flag", ["_draining", "_restart_requested"])
    def test_notification_stops_once_shutdown_or_restart_begins(self, flag):
        """After the restart/shutdown notice a heartbeat would contradict it (#10990)."""
        from gateway.run import GatewayRunner

        runner = object.__new__(GatewayRunner)
        runner._running_agents = {}
        agent = MagicMock()
        runner._running_agents["sess"] = agent
        assert runner._should_emit_long_running_notification("sess", agent, executor_task=None) is True
        setattr(runner, flag, True)
        assert runner._should_emit_long_running_notification("sess", agent, executor_task=None) is False


class TestBusyAckSilentStreak:
    """Suppress busy acks during recent consecutive NO_REPLY turns (#165526)."""

    @staticmethod
    def _setup_busy_session(*, busy_input_mode="queue", streak=0, last_silent_ts=0.0):
        runner, sentinel = _make_runner()
        runner._busy_input_mode = busy_input_mode
        adapter = _make_adapter()
        event = _make_event(text="another photo")
        sk = build_session_key(event.source)
        agent = MagicMock()
        agent._active_children = []
        agent.get_activity_summary.return_value = {
            "api_call_count": 2,
            "max_iterations": 60,
            "current_tool": None,
            "last_activity_ts": time.time(),
            "last_activity_desc": "api",
            "seconds_since_activity": 0.1,
        }
        runner._running_agents[sk] = agent
        state = runner._session_state(sk)
        state.turn.started_ts = time.time() - 5
        state.conversation.silent_streak = streak
        state.conversation.last_silent_ts = last_silent_ts
        runner.adapters[event.source.platform] = adapter
        return runner, sentinel, adapter, event, sk, agent

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streak", [0, 1])
    async def test_streak_below_two_sends_busy_ack(self, monkeypatch, streak):
        """Streak 0 and single silent turn (streak 1) keep busy acks enabled."""
        monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "true")
        now = time.time()
        runner, _sentinel, adapter, event, sk, _agent = self._setup_busy_session(
            streak=streak,
            last_silent_ts=now - 10 if streak else 0.0,
        )

        result = await runner._handle_active_session_busy_message(event, sk)

        assert result is True
        assert adapter._pending_messages.get(sk) is event
        adapter._send_with_retry.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streak,age_seconds", [(2, 10.0), (3, 60.0), (2, 1800.0)])
    async def test_recent_silent_streak_skips_ack_while_queueing_input(
        self, monkeypatch, streak, age_seconds,
    ):
        """Streak >= 2 within 30 minutes suppresses the busy ack while still queueing input."""
        monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "true")
        fixed_now = 1_700_000_000.0
        monkeypatch.setattr("gateway.run_busy.time.time", lambda: fixed_now)
        runner, _sentinel, adapter, event, sk, _agent = self._setup_busy_session(
            busy_input_mode="queue",
            streak=streak,
            last_silent_ts=fixed_now - age_seconds,
        )

        result = await runner._handle_active_session_busy_message(event, sk)

        assert result is True
        assert adapter._pending_messages.get(sk) is event
        adapter._send_with_retry.assert_not_awaited()
        assert runner._session_state(sk).turn.busy_ack_ts == 0.0

    @pytest.mark.asyncio
    async def test_recent_silent_streak_still_interrupts_in_interrupt_mode(self, monkeypatch):
        """Interrupt mode still interrupts and queues the follow-up when ack is suppressed."""
        monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "true")
        fixed_now = 1_700_000_000.0
        monkeypatch.setattr("gateway.run_busy.time.time", lambda: fixed_now)
        runner, _sentinel, adapter, event, sk, agent = self._setup_busy_session(
            busy_input_mode="interrupt",
            streak=2,
            last_silent_ts=fixed_now - 30.0,
        )

        result = await runner._handle_active_session_busy_message(event, sk)

        assert result is True
        assert adapter._pending_messages.get(sk) is event
        agent.interrupt.assert_called_once_with("another photo")
        adapter._send_with_retry.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_stale_silent_streak_older_than_30m_sends_busy_ack(self, monkeypatch):
        """Streak >= 2 older than 30 minutes (> 1800s) resumes sending busy acks."""
        monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "true")
        fixed_now = 1_700_000_000.0
        monkeypatch.setattr("gateway.run_busy.time.time", lambda: fixed_now)
        runner, _sentinel, adapter, event, sk, _agent = self._setup_busy_session(
            streak=4,
            last_silent_ts=fixed_now - 1801.0,
        )

        result = await runner._handle_active_session_busy_message(event, sk)

        assert result is True
        assert adapter._pending_messages.get(sk) is event
        adapter._send_with_retry.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_turn_silence_decisions_drive_and_reset_streak(self, monkeypatch):
        """Consecutive silent turn outcomes suppress acks; any non-silent turn resets the streak."""
        monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "true")
        runner, _sentinel, adapter, event, sk, _agent = self._setup_busy_session()

        # Two consecutive silent turns (including unaddressed silence where DB receipt is skipped).
        await runner._record_room_silence_decision(
            sk, {"final_response": "NO_REPLY"}, True, reply_expected=False,
        )
        assert runner._session_state(sk).conversation.silent_streak == 1
        assert runner._session_state(sk).conversation.last_silent_ts > 0.0

        await runner._record_room_silence_decision(
            sk, {"final_response": "NO_REPLY"}, True, reply_expected=False,
        )
        assert runner._session_state(sk).conversation.silent_streak == 2

        await runner._handle_active_session_busy_message(event, sk)
        assert adapter._pending_messages.get(sk) is event
        adapter._send_with_retry.assert_not_awaited()

        # First spoken/non-silent reply resets the streak so subsequent busy messages ack again.
        await runner._record_room_silence_decision(
            sk, {"final_response": "Here you go!"}, False, reply_expected=True,
        )
        conv = runner._session_state(sk).conversation
        assert conv.silent_streak == 0
        assert conv.last_silent_ts == 0.0

        follow_up = _make_event(text="next question")
        follow_up.source = event.source
        await runner._handle_active_session_busy_message(follow_up, sk)
        adapter._send_with_retry.assert_awaited_once()

        # Conversation boundary clears the streak fields too.
        conv.silent_streak = 3
        conv.last_silent_ts = time.time()
        conv.clear()
        assert conv.silent_streak == 0
        assert conv.last_silent_ts == 0.0

    def test_stalled_setup_notice_unaffected_by_silent_streak(self, monkeypatch):
        """pending_setup_busy_notice still fires past session_stall_timeout during a silent streak."""
        from gateway.run_turn_setup_guard import pending_setup_busy_notice

        monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "true")
        monkeypatch.setenv("HERMES_SESSION_STALL_TIMEOUT", "300")
        runner, sentinel, _adapter, event, sk, _agent = self._setup_busy_session(
            streak=5,
            last_silent_ts=time.time() - 5.0,
        )
        state = runner._session_state(sk)
        state.turn.agent = sentinel
        state.turn.started_ts = time.time() - 600.0
        state.turn.busy_ack_ts = 0.0

        notice = pending_setup_busy_notice(runner, sk, event.source)

        assert notice is not None
        assert "10" in notice



