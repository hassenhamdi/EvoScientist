"""Tests for CLI serve/channel glue behavior."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

from EvoScientist.cli import commands
from EvoScientist.cli.channel import ChannelMessage
from EvoScientist.runtime import get_thread_runtime_registry


def _make_config(
    *,
    default_workdir: str = "",
    channel_enabled: str = "telegram",
    channel_send_thinking: bool = True,
    log_level: str = "warning",
    channel_debug_tracing: bool = False,
    auto_approve: bool = False,
    auto_mode: bool = False,
    enable_ask_user: bool = True,
    webui_bind_host: str = "127.0.0.1",
    webui_port: int = 8010,
    webui_base_path: str = "/webui",
):
    return SimpleNamespace(
        channel_enabled=channel_enabled,
        default_workdir=default_workdir,
        channel_send_thinking=channel_send_thinking,
        log_level=log_level,
        channel_debug_tracing=channel_debug_tracing,
        auto_approve=auto_approve,
        auto_mode=auto_mode,
        enable_ask_user=enable_ask_user,
        provider="anthropic",
        anthropic_auth_mode="api_key",
        openai_auth_mode="api_key",
        webui_bind_host=webui_bind_host,
        webui_port=webui_port,
        webui_base_path=webui_base_path,
    )


def _run_serve_once(
    monkeypatch,
    config,
    *,
    workdir: str | None = None,
    no_thinking: bool = False,
    debug: bool = False,
    cwd: str | None = None,
    auto_approve: bool = False,
    auto_mode: bool = False,
    ask_user: bool = False,
):
    import EvoScientist.config as config_mod
    import EvoScientist.sessions as sessions_mod

    order: list[tuple[str, str | None]] = []
    captured: dict[str, object] = {}
    printed: list[str] = []
    fake_checkpointer = object()

    class _FakeCheckpointerContext:
        async def __aenter__(self):
            captured["checkpointer_entered"] = True
            return fake_checkpointer

        async def __aexit__(self, exc_type, exc, tb):
            captured["checkpointer_closed"] = True
            return False

    def _fake_set_workspace_root(path):
        order.append(("set_workspace_root", str(path)))

    def _fake_ensure_dirs():
        order.append(("ensure_dirs", None))

    def _fake_load_agent(workspace_dir=None, checkpointer=None, config=None):
        captured["workspace_dir"] = workspace_dir
        captured["checkpointer"] = checkpointer
        return object()

    def _fake_start_channels_bus_mode(cfg, agent, thread_id, *, send_thinking=None):
        captured["started"] = True
        captured["send_thinking"] = send_thinking
        captured["thread_id"] = thread_id

    def _fake_channels_stop(channel_type=None, *, runtime=None):
        captured["stopped"] = True

    class _InterruptQueue:
        """A fake queue whose get() immediately raises KeyboardInterrupt."""

        def get(self, timeout=None):
            raise KeyboardInterrupt()

    monkeypatch.setattr(commands, "set_workspace_root", _fake_set_workspace_root)
    monkeypatch.setattr(commands, "ensure_dirs", _fake_ensure_dirs)
    monkeypatch.setattr(commands, "_load_agent", _fake_load_agent)
    monkeypatch.setattr(
        commands, "_start_channels_bus_mode", _fake_start_channels_bus_mode
    )
    monkeypatch.setattr(commands, "_channels_stop", _fake_channels_stop)
    monkeypatch.setattr(commands, "_message_queue", _InterruptQueue())
    monkeypatch.setattr(
        commands.console,
        "print",
        lambda *args, **_kwargs: printed.append(" ".join(str(arg) for arg in args)),
    )

    def _fake_get_effective_config(cli_overrides=None):
        captured["cli_overrides"] = dict(cli_overrides or {})
        merged = vars(config).copy()
        merged.update(cli_overrides or {})
        return SimpleNamespace(**merged)

    monkeypatch.setattr(config_mod, "get_effective_config", _fake_get_effective_config)
    monkeypatch.setattr(config_mod, "apply_config_to_env", lambda _cfg: None)
    monkeypatch.setattr(
        sessions_mod,
        "get_checkpointer",
        lambda: _FakeCheckpointerContext(),
    )

    if cwd is not None:
        monkeypatch.setattr(commands.os, "getcwd", lambda: cwd)

    commands.serve(
        no_thinking=no_thinking,
        workdir=workdir,
        debug=debug,
        auto_approve=auto_approve,
        auto_mode=auto_mode,
        ask_user=ask_user,
    )
    captured["printed"] = printed
    captured["expected_checkpointer"] = fake_checkpointer
    return order, captured


def test_serve_process_message_updates_runtime_assistant(monkeypatch, tmp_path):
    thread_id = f"serve-webui-{time.time_ns()}"

    class _Channel:
        def send_stream_state_nowait(self, **kwargs):
            captured["bridge_metadata"] = kwargs["metadata"]

    captured: dict[str, object] = {}
    msg = ChannelMessage(
        msg_id="msg-1",
        content="hello webui",
        sender=thread_id,
        channel_type="webui",
        metadata={
            "thread_id": thread_id,
            "chat_id": thread_id,
            "webui_request_id": "req-1",
            "workspace_dir": str(tmp_path),
        },
        channel_ref=_Channel(),
        bus_ref=None,
        chat_id=thread_id,
        message_id=None,
    )
    runtime = get_thread_runtime_registry()
    runtime.append_user_message(thread_id, "hello webui")

    def _fake_run_streaming(**kwargs):
        stream_state = SimpleNamespace(response_text="partial answer")
        kwargs["on_stream_event"]("text", stream_state)
        stream_state.response_text = "final answer"
        kwargs["on_stream_event"]("done", stream_state)
        return "final answer"

    monkeypatch.setattr(commands, "run_streaming", _fake_run_streaming)
    monkeypatch.setattr(commands.console, "print", lambda *args, **kwargs: None)

    commands._serve_process_message(
        msg,
        agent=object(),
        thread_id="fallback-thread",
        model="test-model",
        workspace_dir=str(tmp_path),
        show_thinking=True,
    )

    state = runtime.snapshot(thread_id)
    messages = state["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[-1]["content"] == "final answer"
    assert state["isRunning"] is False

    bridge_metadata = captured["bridge_metadata"]
    assert isinstance(bridge_metadata, dict)
    assert bridge_metadata["thread_id"] == thread_id
    assert bridge_metadata["chat_id"] == thread_id
    assert bridge_metadata["workspace_dir"] == str(tmp_path)
    assert bridge_metadata["model"] == "test-model"
    assert bridge_metadata["webui_request_id"] == "req-1"


def test_serve_loads_agent_with_persistent_checkpointer(monkeypatch, tmp_path):
    ws = str((tmp_path / "ws").resolve())
    config = _make_config(default_workdir=ws)

    _, captured = _run_serve_once(monkeypatch, config, workdir=ws)

    assert captured["checkpointer_entered"] is True
    assert captured["checkpointer"] is captured["expected_checkpointer"]
    assert captured["checkpointer_closed"] is True


def test_serve_workdir_has_highest_priority_and_sets_root_before_ensure(
    monkeypatch, tmp_path
):
    cfg_ws = tmp_path / "cfg_ws"
    cli_ws = tmp_path / "cli_ws"
    config = _make_config(default_workdir=str(cfg_ws), channel_send_thinking=True)

    order, captured = _run_serve_once(
        monkeypatch,
        config,
        workdir=str(cli_ws),
    )

    expected = str(cli_ws.resolve())
    assert captured["workspace_dir"] == expected
    assert any(step == ("set_workspace_root", expected) for step in order)
    set_idx = next(i for i, step in enumerate(order) if step[0] == "set_workspace_root")
    ensure_idx = next(i for i, step in enumerate(order) if step[0] == "ensure_dirs")
    assert set_idx < ensure_idx


def test_serve_uses_config_default_workdir_when_no_cli_workdir(monkeypatch, tmp_path):
    cfg_ws = tmp_path / "cfg_ws"
    config = _make_config(default_workdir=str(cfg_ws), channel_send_thinking=True)

    order, captured = _run_serve_once(monkeypatch, config)

    expected = str(cfg_ws.resolve())
    assert captured["workspace_dir"] == expected
    assert ("set_workspace_root", expected) in order


def test_serve_uses_cwd_when_no_workdir_config(monkeypatch, tmp_path):
    cwd = str(tmp_path.resolve())
    config = _make_config(default_workdir="", channel_send_thinking=True)

    order, captured = _run_serve_once(
        monkeypatch,
        config,
        cwd=cwd,
    )

    assert captured["workspace_dir"] == cwd
    assert ("set_workspace_root", cwd) in order


def test_serve_channel_thinking_respects_config_and_no_thinking(monkeypatch, tmp_path):
    ws = str((tmp_path / "ws").resolve())

    _, captured_default = _run_serve_once(
        monkeypatch,
        _make_config(default_workdir=ws, channel_send_thinking=True),
    )
    assert captured_default["send_thinking"] is True

    _, captured_cfg_off = _run_serve_once(
        monkeypatch,
        _make_config(default_workdir=ws, channel_send_thinking=False),
    )
    assert captured_cfg_off["send_thinking"] is False

    _, captured_cli_off = _run_serve_once(
        monkeypatch,
        _make_config(default_workdir=ws, channel_send_thinking=True),
        no_thinking=True,
    )
    assert captured_cli_off["send_thinking"] is False


def test_serve_debug_sets_log_level_and_channel_trace(monkeypatch, tmp_path):
    ws = str((tmp_path / "ws").resolve())
    config = _make_config(default_workdir=ws, channel_send_thinking=True)
    configure_calls: list[tuple[str | None, str | None]] = []
    monkeypatch.delenv("EVOSCIENTIST_LOG_LEVEL", raising=False)
    monkeypatch.delenv("EVOSCIENTIST_CHANNEL_DEBUG_TRACING", raising=False)

    monkeypatch.setattr(
        commands,
        "_configure_logging",
        lambda: configure_calls.append(
            (
                os.environ.get("EVOSCIENTIST_LOG_LEVEL"),
                os.environ.get("EVOSCIENTIST_CHANNEL_DEBUG_TRACING"),
            )
        ),
    )

    _, captured = _run_serve_once(
        monkeypatch,
        config,
        workdir=ws,
        debug=True,
    )

    assert captured["cli_overrides"] == {
        "log_level": "DEBUG",
        "channel_debug_tracing": True,
    }
    assert configure_calls == [("DEBUG", "true")]


def test_serve_auto_approve_only_sets_auto_approve(monkeypatch, tmp_path):
    ws = str((tmp_path / "ws").resolve())
    config = _make_config(default_workdir=ws, enable_ask_user=True)

    _, captured = _run_serve_once(
        monkeypatch,
        config,
        workdir=ws,
        auto_approve=True,
    )

    assert captured["cli_overrides"] == {"auto_approve": True}


def test_serve_auto_mode_implies_auto_approve_and_disables_ask_user(
    monkeypatch, tmp_path
):
    ws = str((tmp_path / "ws").resolve())
    config = _make_config(default_workdir=ws, enable_ask_user=True)

    _, captured = _run_serve_once(
        monkeypatch,
        config,
        workdir=ws,
        auto_mode=True,
        ask_user=True,
    )

    assert captured["cli_overrides"] == {
        "auto_mode": True,
        "auto_approve": True,
        "enable_ask_user": False,
    }


def test_serve_prints_webui_base_when_enabled(monkeypatch, tmp_path):
    ws = str((tmp_path / "ws").resolve())
    config = _make_config(
        default_workdir=ws,
        channel_enabled="webui",
        webui_bind_host="0.0.0.0",
        webui_port=8123,
        webui_base_path="assistant",
    )

    _, captured = _run_serve_once(monkeypatch, config, workdir=ws)

    printed = "\n".join(captured["printed"])
    assert "WebUI base: http://localhost:8123/assistant" in printed
    assert "WebUI bind: 0.0.0.0:8123" in printed
