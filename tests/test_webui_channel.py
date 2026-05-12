import asyncio
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

from EvoScientist.channels.bus import MessageBus
from EvoScientist.channels.bus.events import InboundMessage, OutboundMessage
from EvoScientist.channels.channel_manager import available_channels
from EvoScientist.channels.consumer import InboundConsumer
from EvoScientist.channels.webui import create_from_config
from EvoScientist.channels.webui.channel import (
    WebUIChannel,
    WebUIConfig,
    _merge_transcripts,
    _PendingRun,
    _runtime_transcript_or_merged,
)
from EvoScientist.runtime import build_runtime_bridge, mark_run_finished
from EvoScientist.runtime.command_runtime import (
    build_command_catalog,
    execute_command_line,
)
from EvoScientist.runtime.native_ui import (
    get_models_overview,
    get_ui_stats,
    get_workspace_tree,
    set_provider_base_url,
)
from EvoScientist.runtime.thread_registry import ThreadRuntimeRegistry


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


def test_webui_registered():
    assert "webui" in available_channels()


def test_create_channel_lazily_imports_webui_from_fresh_process():
    code = """
from types import SimpleNamespace
from EvoScientist.channels.channel_manager import create_channel

config = SimpleNamespace(
    webui_bind_host="127.0.0.1",
    webui_port=8010,
    webui_api_key="",
    webui_base_path="/webui",
)
channel = create_channel("webui", config)
print(channel.name)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "webui"


def test_webui_create_from_config():
    config = SimpleNamespace(
        webui_bind_host="0.0.0.0",
        webui_port=8123,
        webui_api_key="secret",
        webui_base_path="/assistant",
    )
    channel = create_from_config(config)
    assert isinstance(channel, WebUIChannel)
    assert channel.config.bind_host == "0.0.0.0"
    assert channel.config.webhook_port == 8123
    assert channel.config.api_key == "secret"
    assert channel.config.base_path == "/assistant"


def test_webui_config_defaults_to_localhost_bind():
    channel = WebUIChannel(WebUIConfig())
    assert channel.config.bind_host == "127.0.0.1"
    assert channel._get_webhook_host() == "127.0.0.1"


def test_webui_apply_commands_is_append_only():
    channel = WebUIChannel(WebUIConfig())
    state = {
        "messages": [
            {"id": "m1", "role": "user", "content": "old"},
            {"id": "m2", "role": "assistant", "content": "reply"},
            {"id": "m3", "role": "user", "content": "stale"},
        ]
    }
    updated, latest_text = channel._apply_commands(
        state,
        [
            {
                "type": "add-message",
                "parentId": "m1",
                "message": {
                    "id": "u2",
                    "parts": [{"type": "text", "text": "new prompt"}],
                },
            }
        ],
    )

    assert latest_text == "new prompt"
    assert [m["id"] for m in updated["messages"][:4]] == ["m1", "m2", "m3", "u2"]
    assert updated["messages"][-1]["role"] == "assistant"
    assert updated["isRunning"] is True


def test_webui_merge_transcripts_avoids_duplicate_completed_turn():
    persisted = [
        {"id": "p-u1", "role": "user", "content": "old"},
        {"id": "p-a1", "role": "assistant", "content": "old answer"},
        {"id": "p-u2", "role": "user", "content": "new prompt"},
        {"id": "p-a2", "role": "assistant", "content": "final answer"},
    ]
    live = [
        {"id": "l-u1", "role": "user", "content": "old"},
        # Simulates harmless formatting drift in persisted/live history.
        {"id": "l-a1", "role": "assistant", "content": "old answer\n"},
        {"id": "l-u2", "role": "user", "content": "new prompt"},
        {"id": "l-a2", "role": "assistant", "content": "final answer"},
    ]

    merged = _merge_transcripts(persisted, live)

    assert [message["content"] for message in merged] == [
        "old",
        "old answer\n",
        "new prompt",
        "final answer",
    ]


def test_webui_merge_transcripts_prefers_live_current_suffix():
    persisted = [
        {"id": "p-u1", "role": "user", "content": "old"},
        {"id": "p-a1", "role": "assistant", "content": "old answer"},
        {"id": "p-u2", "role": "user", "content": "new prompt"},
        {"id": "p-a2", "role": "assistant", "content": "final answer"},
    ]
    live = [
        {"id": "l-u2", "role": "user", "content": "new prompt"},
        {"id": "l-a2", "role": "assistant", "content": "final answer"},
    ]

    merged = _merge_transcripts(persisted, live)

    assert [message["id"] for message in merged] == [
        "p-u1",
        "p-a1",
        "l-u2",
        "l-a2",
    ]


def test_webui_merge_transcripts_collapses_live_duplicate_suffix_block():
    persisted = [
        {"id": "p-u1", "role": "user", "content": "old"},
        {"id": "p-a1", "role": "assistant", "content": "old answer"},
        {"id": "p-u2", "role": "user", "content": "new prompt"},
        {"id": "p-a2", "role": "assistant", "content": "final answer"},
    ]
    live = [
        {"id": "l-u1", "role": "user", "content": "old"},
        {"id": "l-a1", "role": "assistant", "content": "old answer"},
        {"id": "l-u2", "role": "user", "content": "new prompt"},
        {"id": "l-a2", "role": "assistant", "content": "final answer"},
        {"id": "l-u2-dup", "role": "user", "content": "new prompt"},
        {"id": "l-a2-dup", "role": "assistant", "content": "final answer"},
    ]

    merged = _merge_transcripts(persisted, live)

    assert [message["content"] for message in merged] == [
        "old",
        "old answer",
        "new prompt",
        "final answer",
    ]


def test_webui_merge_transcripts_collapses_normalized_live_duplicate_block():
    persisted = [
        {"id": "p-u1", "role": "user", "content": "new prompt"},
        {"id": "p-a1", "role": "assistant", "content": "final answer\n\n"},
    ]
    live = [
        {"id": "l-u1", "role": "user", "content": "new   prompt"},
        {"id": "l-a1", "role": "assistant", "content": "final answer"},
    ]

    merged = _merge_transcripts(persisted, live)

    assert [message["id"] for message in merged] == ["l-u1", "l-a1"]


def test_webui_live_runtime_context_prefers_runtime_transcript():
    persisted = [
        {"id": "p-u1", "role": "user", "content": "query"},
        {"id": "p-a1", "role": "assistant", "content": "answer"},
    ]
    runtime_state = {
        "messages": [
            {"id": "l-u1", "role": "user", "content": "query", "createdAt": "2"},
            {"id": "l-a1", "role": "assistant", "content": "answer", "createdAt": "4"},
        ],
        "activity": [
            {
                "id": "activity-1",
                "type": "subagent_start",
                "agent": "research-agent",
                "title": "Started research-agent",
                "status": "running",
                "createdAt": "3",
            }
        ],
        "isRunning": False,
    }

    merged = _runtime_transcript_or_merged(persisted, runtime_state)

    assert [message["id"] for message in merged] == ["l-u1", "l-a1"]


def test_webui_check_auth():
    channel = WebUIChannel(WebUIConfig(api_key="secret"))
    ok_request = SimpleNamespace(
        headers={"Authorization": "Bearer secret", "X-API-Key": ""},
    )
    bad_request = SimpleNamespace(headers={"Authorization": "Bearer nope"})

    assert channel._check_auth(ok_request) is True
    assert channel._check_auth(bad_request) is False


def test_extract_thread_id_prefers_query_over_header():
    channel = WebUIChannel(WebUIConfig())
    request = SimpleNamespace(
        headers={"X-Thread-Id": "cli-thread"},
        query={"threadId": "webui-thread"},
    )

    thread_id = channel._extract_thread_id(request, {"threadId": "payload-thread"})
    assert thread_id == "webui-thread"


def test_handle_assistant_prefers_payload_thread_over_header():
    async def _case():
        channel = WebUIChannel(WebUIConfig())
        payload = {
            "threadId": "payload-thread",
            "commands": [
                {
                    "type": "add-message",
                    "message": {
                        "id": "u1",
                        "parts": [{"type": "text", "text": "hello"}],
                    },
                }
            ],
        }

        class _Request:
            def __init__(self) -> None:
                self.headers = {"X-Thread-Id": "header-thread"}
                self.query: dict[str, str] = {}

            async def json(self):
                return payload

        captured: dict[str, str] = {}

        async def _register(pending):
            captured["pending_thread_id"] = pending.thread_id
            return True

        async def _resolve_workspace(thread_id: str):
            captured["workspace_thread_id"] = thread_id
            return "/tmp/workspace-payload"

        async def _publish_inbound(**kwargs):
            captured["inbound_thread_id"] = str(kwargs.get("thread_id", ""))

        async def _stream_pending(_request, pending):
            return pending.thread_id

        channel._register_pending_run = _register
        channel._resolve_or_create_workspace = _resolve_workspace
        channel._publish_inbound = _publish_inbound
        channel._stream_pending_run = _stream_pending

        result = await channel._handle_assistant(_Request())
        assert result == "payload-thread"
        assert captured["pending_thread_id"] == "payload-thread"
        assert captured["workspace_thread_id"] == "payload-thread"
        assert captured["inbound_thread_id"] == "payload-thread"

    _run(_case())


def test_workspace_name_for_thread_is_sanitized():
    name = WebUIChannel._workspace_name_for_thread("webui:thread/with spaces")
    assert name.startswith("webui_")
    assert ":" not in name
    assert "/" not in name
    assert " " not in name
    assert (
        WebUIChannel._workspace_name_for_thread(
            "webui_fe51316f-3f2c-4910-af37-33a1fb8b173b"
        )
        == "webui_fe51316f-3f2c-4910-af37-33a1fb8b173b"
    )


def test_workspace_tree_accepts_explicit_workspace_without_thread_metadata(tmp_path):
    (tmp_path / "notes.md").write_text("# Notes\n", encoding="utf-8")

    async def _case():
        payload = await get_workspace_tree(
            thread_id="new-webui-thread",
            workspace_dir=str(tmp_path),
        )
        assert payload["threadId"] == "new-webui-thread"
        assert payload["workspaceDir"] == str(tmp_path)
        assert [entry["name"] for entry in payload["entries"]] == ["notes.md"]

    _run(_case())


def test_webui_files_tree_creates_workspace_for_new_thread(monkeypatch):
    async def _case():
        channel = WebUIChannel(WebUIConfig())
        captured: dict[str, str] = {}

        class _Request:
            def __init__(self) -> None:
                self.headers = {"Origin": "http://localhost:3000"}
                self.query = {"threadId": "new-thread", "path": ""}

        async def _resolve_workspace(thread_id: str):
            captured["resolved_thread_id"] = thread_id
            return "/tmp/new-thread-workspace"

        async def _get_workspace_tree(**kwargs):
            captured["tree_thread_id"] = kwargs["thread_id"]
            captured["tree_workspace_dir"] = kwargs["workspace_dir"]
            return {
                "ok": True,
                "threadId": kwargs["thread_id"],
                "workspaceDir": kwargs["workspace_dir"],
                "path": kwargs["relative_path"],
                "entries": [],
            }

        monkeypatch.setattr(channel, "_resolve_or_create_workspace", _resolve_workspace)
        monkeypatch.setattr(
            "EvoScientist.channels.webui.channel.get_workspace_tree",
            _get_workspace_tree,
        )

        response = await channel._handle_ui_files_tree(_Request())

        assert response.status == 200
        assert captured["resolved_thread_id"] == "new-thread"
        assert captured["tree_thread_id"] == "new-thread"
        assert captured["tree_workspace_dir"] == "/tmp/new-thread-workspace"

    _run(_case())


def test_webui_send_updates_pending_run():
    async def _case():
        channel = WebUIChannel(WebUIConfig())
        pending = _PendingRun(
            thread_id="thread-1",
            state={
                "messages": [
                    {
                        "id": "assistant-1",
                        "role": "assistant",
                        "content": "",
                    }
                ],
                "status": "thinking",
                "isRunning": True,
            },
            assistant_message_id="assistant-1",
        )
        await channel._register_pending_run(pending)

        result = await channel.send(
            OutboundMessage(
                channel="webui",
                chat_id="thread-1",
                content="hello world",
            )
        )
        assert result is True

        item1 = await pending.queue.get()
        item2 = await pending.queue.get()
        item3 = await pending.queue.get()

        assert item1[0] == "ops"
        assert item2 == (
            "ops",
            [
                {"type": "set", "path": ["isRunning"], "value": False},
                {"type": "set", "path": ["subagents"], "value": []},
            ],
        )
        assert item3 == ("close", None)
        assert pending.state["messages"][0]["content"] == "hello world"
        assert pending.state["isRunning"] is False
        assert pending.state["subagents"] == []

    _run(_case())


def test_publish_inbound_includes_workspace_dir():
    async def _case():
        channel = WebUIChannel(WebUIConfig())

        class _CaptureBus:
            captured = None

            async def publish_inbound(self, msg):
                self.captured = msg

        bus = _CaptureBus()
        channel.set_bus(bus)
        await channel._publish_inbound(
            thread_id="thread-1",
            content="hello",
            request_id="req-1",
            workspace_dir="/tmp/workspace-one",
        )

        assert bus.captured is not None
        assert bus.captured.metadata["thread_id"] == "thread-1"
        assert bus.captured.metadata["workspace_dir"] == "/tmp/workspace-one"

    _run(_case())


def test_webui_messages_submit_appends_backend_owned_user_message(monkeypatch):
    async def _case():
        channel = WebUIChannel(WebUIConfig())
        payload = {"threadId": "thread-submit", "content": "hello from webui"}
        captured: dict[str, str] = {}

        class _Request:
            def __init__(self) -> None:
                self.headers = {"X-Thread-Id": "header-thread"}
                self.query: dict[str, str] = {}

            async def json(self):
                return payload

        async def _resolve_workspace(thread_id: str):
            captured["workspace_thread_id"] = thread_id
            return "/tmp/webui-submit-workspace"

        async def _publish_inbound(**kwargs):
            captured["inbound_thread_id"] = str(kwargs.get("thread_id", ""))
            captured["content"] = str(kwargs.get("content", ""))
            captured["workspace_dir"] = str(kwargs.get("workspace_dir", ""))

        async def _load_persisted(_thread_id: str):
            return [
                {
                    "id": "user-old",
                    "role": "user",
                    "content": "old prompt",
                },
                {
                    "id": "assistant-old",
                    "role": "assistant",
                    "content": "old answer",
                },
            ]

        monkeypatch.setattr(channel, "_resolve_or_create_workspace", _resolve_workspace)
        monkeypatch.setattr(channel, "_publish_inbound", _publish_inbound)
        monkeypatch.setattr(channel, "_load_persisted_webui_messages", _load_persisted)

        response = await channel._handle_messages_submit(_Request())
        body = json.loads(response.text)

        assert response.status == 200
        assert body["ok"] is True
        assert captured["workspace_thread_id"] == "thread-submit"
        assert captured["inbound_thread_id"] == "thread-submit"
        assert captured["workspace_dir"] == "/tmp/webui-submit-workspace"
        assert captured["content"] == "hello from webui"
        assert [message["content"] for message in body["state"]["messages"]] == [
            "old prompt",
            "old answer",
            "hello from webui",
        ]
        assert body["state"]["isRunning"] is True

    _run(_case())


def test_consumer_prefers_explicit_thread_id():
    consumer = InboundConsumer(
        bus=MessageBus(),
        manager=SimpleNamespace(get_channel=lambda _name: None),
        agent=object(),
        thread_id="fallback",
    )
    msg = InboundMessage(
        channel="webui",
        sender_id="sender-1",
        chat_id="chat-1",
        content="hello",
        metadata={"thread_id": "thread-123"},
    )

    assert consumer._resolve_thread_id(msg) == "thread-123"


def test_consumer_passes_inbound_metadata_to_stream(monkeypatch):
    captured: dict[str, object] = {}

    async def _fake_stream_agent_events(
        agent,
        message,
        thread_id,
        metadata=None,
        media=None,
    ):
        captured["thread_id"] = thread_id
        captured["metadata"] = metadata
        yield {"type": "done", "content": "ok"}

    monkeypatch.setattr(
        "EvoScientist.stream.events.stream_agent_events",
        _fake_stream_agent_events,
    )

    async def _case():
        bus = MessageBus()
        consumer = InboundConsumer(
            bus=bus,
            manager=SimpleNamespace(get_channel=lambda _name: None),
            agent=object(),
            thread_id="fallback",
        )
        msg = InboundMessage(
            channel="webui",
            sender_id="sender-1",
            chat_id="chat-1",
            content="hello",
            metadata={"thread_id": "thread-123", "workspace_dir": "/tmp/ws"},
        )
        await consumer._stream_with_hitl(msg, None, "thread-123", msg.session_key)
        outbound = await bus.consume_outbound()
        assert outbound.content == "ok"

    _run(_case())
    assert captured["thread_id"] == "thread-123"
    assert isinstance(captured["metadata"], dict)
    assert captured["metadata"]["workspace_dir"] == "/tmp/ws"


def test_command_catalog_exposes_help():
    catalog = build_command_catalog()
    names = {entry["name"] for entry in catalog}
    assert "/help" in names


def test_command_catalog_exposes_native_ui_actions():
    catalog = build_command_catalog()
    by_name = {entry["name"]: entry for entry in catalog}

    assert by_name["/help"]["nativeAction"] == "show_help"
    assert by_name["/threads"]["nativeAction"] == "show_threads"
    assert by_name["/delete"]["nativeAction"] == "delete_thread"
    assert by_name["/model"]["nativeAction"] == "switch_model"
    assert by_name["/evoskills"]["nativeAction"] == "browse_skills"
    assert by_name["/install-mcp"]["nativeAction"] == "browse_mcp"
    assert by_name["/channel"]["nativeAction"] == "manage_channels"
    assert by_name["/exit"]["nativeAction"] == "exit_session"


def test_webui_routes_include_native_ui_endpoints():
    channel = WebUIChannel(WebUIConfig())
    routes = {(method, path) for method, path, _handler in channel._webhook_routes()}

    assert ("GET", "/webui/ui/stats") in routes
    assert ("GET", "/webui/ui/skills") in routes
    assert ("POST", "/webui/ui/skills/install") in routes
    assert ("GET", "/webui/ui/models") in routes
    assert ("POST", "/webui/ui/models/switch") in routes
    assert ("POST", "/webui/ui/providers/key") in routes
    assert ("POST", "/webui/ui/providers/base-url") in routes
    assert ("GET", "/webui/ui/mcp") in routes
    assert ("POST", "/webui/ui/mcp/install") in routes
    assert ("GET", "/webui/ui/channels") in routes
    assert ("POST", "/webui/ui/channels/start") in routes
    assert ("GET", "/webui/ui/files/tree") in routes
    assert ("GET", "/webui/ui/files/read") in routes
    assert ("GET", "/webui/ui/files/download-all") in routes
    assert ("POST", "/webui/ui/session/shutdown") in routes
    assert ("POST", "/webui/messages") in routes


def test_ui_stats_reports_skills_and_memories(monkeypatch, tmp_path):
    import EvoScientist.paths as paths_mod
    import EvoScientist.tools.skills_manager as skills_manager

    memories_dir = tmp_path / "memories"
    memories_dir.mkdir()
    (memories_dir / "MEMORY.md").write_text("remember this\n", encoding="utf-8")
    (memories_dir / ".hidden.md").write_text("ignore\n", encoding="utf-8")
    hidden_dir = memories_dir / ".hidden"
    hidden_dir.mkdir()
    (hidden_dir / "secret.md").write_text("ignore\n", encoding="utf-8")
    nested_dir = memories_dir / "research"
    nested_dir.mkdir()
    (nested_dir / "notes.md").write_text("notes\n", encoding="utf-8")
    skill_dir = tmp_path / "skill-a"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("---\nname: skill-a\n---\n", encoding="utf-8")

    monkeypatch.setattr(paths_mod, "MEMORIES_DIR", memories_dir)
    monkeypatch.setattr(
        skills_manager,
        "list_skills",
        lambda include_system=False: [
            SimpleNamespace(
                name="skill-a",
                source="workspace",
                path=skill_dir,
            )
        ],
    )

    payload = _run(get_ui_stats())

    assert payload["skills"]["total"] == 1
    assert payload["skills"]["items"][0]["key"].startswith("workspace:skill-a:")
    assert payload["skills"]["items"][0]["updatedAt"]
    assert payload["memories"]["total"] == 2
    assert [item["path"] for item in payload["memories"]["items"]] == [
        "MEMORY.md",
        "research/notes.md",
    ]
    assert all(item["updatedAt"] for item in payload["memories"]["items"])


def test_ui_stats_handles_missing_memory_dir(monkeypatch, tmp_path):
    import EvoScientist.paths as paths_mod
    import EvoScientist.tools.skills_manager as skills_manager

    monkeypatch.setattr(paths_mod, "MEMORIES_DIR", tmp_path / "missing")
    monkeypatch.setattr(skills_manager, "list_skills", lambda include_system=False: [])

    payload = _run(get_ui_stats())

    assert payload["skills"] == {"total": 0, "items": []}
    assert payload["memories"] == {"total": 0, "items": []}


def test_provider_base_url_update_writes_config_and_env(monkeypatch):
    config = SimpleNamespace(custom_openai_base_url="https://llm.example/v1")
    saved: dict[str, str] = {}

    def _set_config_value(key, value):
        saved[key] = value
        setattr(config, key, value)
        return True

    monkeypatch.delenv("CUSTOM_OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr("EvoScientist.config.set_config_value", _set_config_value)
    monkeypatch.setattr("EvoScientist.config.load_config", lambda: config)
    monkeypatch.setattr("EvoScientist.config.apply_config_to_env", lambda _config: None)
    monkeypatch.setattr(
        "EvoScientist.EvoScientist._ensure_config",
        lambda next_config=None: next_config or config,
    )

    result = _run(set_provider_base_url("custom-openai", "https://llm.example/v1/"))

    assert result["ok"] is True
    assert saved == {"custom_openai_base_url": "https://llm.example/v1"}
    assert os.environ["CUSTOM_OPENAI_BASE_URL"] == "https://llm.example/v1"
    assert result["auth"]["baseUrl"] == "https://llm.example/v1"
    assert result["auth"]["supportsBaseUrlUpdate"] is True


def test_models_overview_exposes_empty_ollama_provider(monkeypatch):
    config = SimpleNamespace(model="", provider="", ollama_base_url="")

    monkeypatch.setattr(
        "EvoScientist.EvoScientist._ensure_config",
        lambda next_config=None: next_config or config,
    )
    monkeypatch.setattr("EvoScientist.llm.models.list_models_by_provider", lambda: [])

    overview = _run(get_models_overview())
    providers = {entry["provider"]: entry for entry in overview["providers"]}

    assert "ollama" in providers
    assert providers["ollama"]["models"] == []
    assert providers["ollama"]["supportsBaseUrlUpdate"] is True


def test_execute_command_line_help():
    async def _case():
        result = await execute_command_line(
            "/help",
            thread_id="thread-1",
            agent=object(),
            workspace_dir=None,
        )
        assert result.executed is True
        assert result.command == "/help"
        assert result.outputs

    _run(_case())


def test_execute_command_line_passes_channel_runtime_and_checkpointer():
    async def _case():
        from EvoScientist.commands.base import ChannelRuntime

        runtime = ChannelRuntime(agent="runtime-agent", thread_id="thread-1")
        checkpointer = object()
        captured = {}

        async def _fake_execute(command_line, ctx):
            captured["command_line"] = command_line
            captured["channel_runtime"] = ctx.channel_runtime
            captured["checkpointer"] = ctx.checkpointer
            return True

        with patch(
            "EvoScientist.runtime.command_runtime.command_manager.execute",
            new=_fake_execute,
        ):
            result = await execute_command_line(
                "/current",
                thread_id="thread-1",
                agent="agent",
                workspace_dir=None,
                checkpointer=checkpointer,
                channel_runtime=runtime,
            )

        assert result.executed is True
        assert captured["command_line"] == "/current"
        assert captured["channel_runtime"] is runtime
        assert captured["checkpointer"] is checkpointer

    _run(_case())


def test_webui_commands_execute_uses_runtime_checkpointer(monkeypatch):
    async def _case():
        from EvoScientist.commands.base import ChannelRuntime

        checkpointer = object()
        runtime = ChannelRuntime(
            agent="runtime-agent",
            thread_id="thread-1",
            checkpointer=checkpointer,
        )
        channel = WebUIChannel(WebUIConfig())
        captured: dict[str, object] = {}

        class _Request:
            def __init__(self) -> None:
                self.headers: dict[str, str] = {}
                self.query: dict[str, str] = {}

            async def json(self):
                return {"threadId": "thread-1", "command": "/current"}

        class _Result:
            executed = True
            resolved_thread_id = "thread-1"

            def to_dict(self):
                return {"executed": True, "outputs": []}

        async def _fake_execute_command_line(command_line, **kwargs):
            captured["command_line"] = command_line
            captured.update(kwargs)
            return _Result()

        async def _fake_workspace(_thread_id: str):
            return "/tmp/ws"

        monkeypatch.setattr(channel, "_resolve_command_runtime", lambda: runtime)
        monkeypatch.setattr(channel, "_resolve_command_agent", lambda: "runtime-agent")
        monkeypatch.setattr(channel, "_resolve_command_workspace", _fake_workspace)
        monkeypatch.setattr(
            "EvoScientist.channels.webui.channel.execute_command_line",
            _fake_execute_command_line,
        )

        response = await channel._handle_commands_execute(_Request())

        assert response.status == 200
        assert captured["command_line"] == "/current"
        assert captured["checkpointer"] is checkpointer
        assert captured["channel_runtime"] is runtime

    _run(_case())


def test_webui_model_switch_uses_runtime_checkpointer(monkeypatch):
    async def _case():
        from EvoScientist.commands.base import ChannelRuntime

        checkpointer = object()
        runtime = ChannelRuntime(
            agent="runtime-agent",
            thread_id="thread-1",
            checkpointer=checkpointer,
        )
        channel = WebUIChannel(WebUIConfig())
        captured: dict[str, object] = {}

        class _Request:
            def __init__(self) -> None:
                self.headers: dict[str, str] = {}
                self.query: dict[str, str] = {}

            async def json(self):
                return {
                    "threadId": "thread-1",
                    "modelName": "claude-sonnet-4-6",
                    "provider": "anthropic",
                }

        class _Result:
            executed = True
            resolved_thread_id = "thread-1"

            def to_dict(self):
                return {"executed": True, "outputs": []}

        async def _fake_execute_command_line(command_line, **kwargs):
            captured["command_line"] = command_line
            captured.update(kwargs)
            return _Result()

        async def _fake_workspace(_thread_id: str):
            return "/tmp/ws"

        async def _fake_models_overview():
            return {"providers": [], "current": {"model": "", "provider": ""}}

        monkeypatch.setattr(channel, "_resolve_command_runtime", lambda: runtime)
        monkeypatch.setattr(channel, "_resolve_command_agent", lambda: "runtime-agent")
        monkeypatch.setattr(channel, "_resolve_command_workspace", _fake_workspace)
        monkeypatch.setattr(
            "EvoScientist.channels.webui.channel.execute_command_line",
            _fake_execute_command_line,
        )
        monkeypatch.setattr(
            "EvoScientist.channels.webui.channel.get_models_overview",
            _fake_models_overview,
        )

        response = await channel._handle_ui_models_switch(_Request())

        assert response.status == 200
        assert captured["command_line"] == "/model claude-sonnet-4-6 anthropic"
        assert captured["checkpointer"] is checkpointer
        assert captured["channel_runtime"] is runtime

    _run(_case())


def test_runtime_registry_tracks_file_tool_calls():
    registry = ThreadRuntimeRegistry()
    thread_id = "thread-write-file"

    registry.begin_run(thread_id)
    registry.apply_tool_event(
        thread_id,
        "tool_call",
        {
            "id": "tool-0",
            "name": "write_file",
            "args": {},
        },
    )
    registry.apply_tool_event(
        thread_id,
        "tool_call",
        {
            "id": "tool-0",
            "name": "write_file",
            "args": {"path": "reports/intro.md"},
        },
    )
    assert registry.snapshot(thread_id).get("activity") == []
    registry.apply_tool_event(
        thread_id,
        "tool_result",
        {
            "id": "tool-0",
            "name": "write_file",
            "content": "[OK] wrote file",
            "success": True,
        },
    )
    registry.apply_tool_event(
        thread_id,
        "tool_call",
        {
            "id": "tool-1",
            "name": "write_file",
            "args": {"path": "reports/summary.md"},
        },
    )
    registry.apply_tool_event(
        thread_id,
        "tool_result",
        {
            "id": "tool-1",
            "name": "write_file",
            "content": "[OK] wrote file",
            "success": True,
        },
    )
    registry.apply_tool_event(
        thread_id,
        "tool_result",
        {
            "id": "tool-1",
            "name": "write_file",
            "content": "[OK] wrote file",
            "success": True,
        },
    )
    registry.apply_tool_event(
        thread_id,
        "tool_call",
        {
            "id": "tool-2",
            "name": "edit_file",
            "args": {"path": "reports/summary.md"},
        },
    )
    registry.apply_tool_event(
        thread_id,
        "tool_result",
        {
            "id": "tool-2",
            "name": "edit_file",
            "content": "[OK] edited file",
            "success": True,
        },
    )

    state = registry.snapshot(thread_id)
    file_events = [
        item
        for item in state.get("activity", [])
        if isinstance(item, dict) and item.get("type") in {"write_file", "edit_file"}
    ]

    assert len(file_events) == 3
    assert [item["filePath"] for item in file_events] == [
        "reports/intro.md",
        "reports/summary.md",
        "reports/summary.md",
    ]


def test_runtime_registry_tracks_backend_owned_messages():
    registry = ThreadRuntimeRegistry()
    thread_id = "thread-messages"

    registry.seed_messages(
        thread_id,
        [{"id": "u0", "role": "user", "content": "before"}],
    )
    registry.append_user_message(thread_id, "new prompt", message_id="u1")
    assistant = registry.start_assistant_message(thread_id, message_id="a1")
    registry.append_assistant_delta(thread_id, "hel", message_id=assistant["id"])
    registry.append_assistant_delta(thread_id, "lo", message_id=assistant["id"])
    registry.finish_assistant_message(thread_id, message_id=assistant["id"])

    state = registry.snapshot(thread_id)
    assert [message["content"] for message in state["messages"]] == [
        "before",
        "new prompt",
        "hello",
    ]

    _cursor, events = registry.events_since(thread_id, 0)
    assert [event["type"] for event in events] == [
        "messages_seeded",
        "user_message",
        "assistant_start",
        "assistant_delta",
        "assistant_delta",
        "assistant_done",
    ]


def test_runtime_registry_reuses_seeded_current_turn_messages():
    registry = ThreadRuntimeRegistry()
    thread_id = "thread-seeded-current"

    registry.seed_messages(
        thread_id,
        [
            {"id": "u1", "role": "user", "content": "new prompt"},
        ],
    )
    user = registry.append_user_message(thread_id, "new   prompt")
    assistant = registry.start_assistant_message(thread_id)
    registry.set_assistant_message_content(
        thread_id,
        "updated answer",
        message_id=assistant["id"],
    )

    state = registry.snapshot(thread_id)

    assert user["id"] == "u1"
    assert assistant["id"].startswith("assistant_")
    assert [(message["role"], message["content"]) for message in state["messages"]] == [
        ("user", "new prompt"),
        ("assistant", "updated answer"),
    ]


def test_runtime_registry_timestamps_live_prompts_and_status():
    registry = ThreadRuntimeRegistry()
    thread_id = "thread-live-state"

    registry.set_status(thread_id, status="Thinking...", is_running=True)
    registry.set_prompt(
        thread_id,
        approval={
            "kind": "tool_approval",
            "title": "Approval Required",
            "options": [],
            "actions": [],
        },
        ask_user={
            "title": "Question",
            "question": "Continue?",
            "required": True,
            "type": "text",
            "choices": [],
        },
    )

    state = registry.snapshot(thread_id)
    assert isinstance(state.get("statusCreatedAt"), str)
    assert isinstance(state["approval"].get("createdAt"), str)
    assert isinstance(state["askUser"].get("createdAt"), str)

    registry.set_status(thread_id, status=None, is_running=False)
    registry.set_prompt(thread_id, approval=None, ask_user=None)

    cleared = registry.snapshot(thread_id)
    assert cleared["statusCreatedAt"] is None
    assert cleared["approval"] is None
    assert cleared["askUser"] is None


def test_runtime_registry_persists_ask_user_question_and_answer():
    registry = ThreadRuntimeRegistry()
    thread_id = "thread-ask-user-history"

    registry.set_prompt(
        thread_id,
        ask_user={
            "id": "ask-1",
            "title": "Question 1/1",
            "question": "Which direction should we take?",
            "required": True,
            "type": "text",
            "choices": [],
        },
    )
    registry.record_ask_user_reply(thread_id, "Use the fast path")
    registry.set_prompt(thread_id, ask_user=None)

    activity = registry.snapshot(thread_id)["activity"]
    assert [item["type"] for item in activity] == [
        "ask_user_prompt",
        "ask_user_reply",
    ]
    assert activity[0]["detail"] == "Which direction should we take?"
    assert activity[1]["detail"] == "Use the fast path"
    assert activity[1]["question"] == "Which direction should we take?"


def test_runtime_registry_dedupes_queued_and_recorded_ask_user_reply():
    registry = ThreadRuntimeRegistry()
    thread_id = "thread-ask-user-dedupe"

    registry.set_prompt(
        thread_id,
        ask_user={
            "id": "ask-2",
            "title": "Question 1/1",
            "question": "Proceed?",
            "required": True,
            "type": "text",
            "choices": [],
        },
    )
    registry.submit_ask_user_reply(thread_id, "yes")
    registry.record_ask_user_reply(thread_id, "yes")

    activity = registry.snapshot(thread_id)["activity"]
    assert [item["type"] for item in activity] == [
        "ask_user_prompt",
        "ask_user_reply",
    ]


def test_webui_channel_skips_duplicate_runtime_subagent_events_from_bridge():
    registry = ThreadRuntimeRegistry()
    channel = WebUIChannel(WebUIConfig())
    channel._runtime = registry
    thread_id = "thread-subagent-bridge"
    bridge = build_runtime_bridge(
        thread_id=thread_id,
        channel=channel,
        metadata={"chat_id": thread_id, "thread_id": thread_id},
        registry=registry,
    )

    assert bridge.on_raw_stream_event is not None
    bridge.on_raw_stream_event(
        {
            "type": "subagent_tool_call",
            "subagent": "research-agent",
            "instance_id": "research-agent:1",
            "name": "execute",
            "args": {},
            "id": "tool-1",
        }
    )

    state = registry.snapshot(thread_id)
    activity = state.get("activity", [])
    assert len(activity) == 1
    assert activity[0]["type"] == "subagent_tool_call"
    assert activity[0]["subagentId"] == "research-agent:1"


def test_webui_channel_direct_subagent_events_still_update_runtime():
    registry = ThreadRuntimeRegistry()
    channel = WebUIChannel(WebUIConfig())
    channel._runtime = registry
    thread_id = "thread-subagent-direct"

    channel.send_subagent_event_nowait(
        sender=thread_id,
        event_type="subagent_text",
        payload={
            "type": "subagent_text",
            "subagent": "research-agent",
            "instance_id": "research-agent:2",
            "content": "chunk",
        },
        metadata={"chat_id": thread_id, "thread_id": thread_id},
    )

    state = registry.snapshot(thread_id)
    activity = state.get("activity", [])
    assert len(activity) == 1
    assert activity[0]["type"] == "subagent_text"
    assert activity[0]["subagentId"] == "research-agent:2"


def test_runtime_registry_coalesces_subagent_text_without_evicting_tools():
    registry = ThreadRuntimeRegistry()
    thread_id = "thread-subagent-text-retention"
    payload_base = {
        "subagent": "research-agent",
        "instance_id": "research-agent:retention",
    }

    registry.apply_subagent_event(
        thread_id,
        "subagent_start",
        {
            **payload_base,
            "description": "research",
        },
    )
    registry.apply_subagent_event(
        thread_id,
        "subagent_tool_call",
        {
            **payload_base,
            "name": "execute",
            "args": {},
        },
    )
    registry.apply_subagent_event(
        thread_id,
        "subagent_tool_result",
        {
            **payload_base,
            "name": "execute",
            "content": "tool result",
            "success": True,
        },
    )
    for index in range(250):
        registry.apply_subagent_event(
            thread_id,
            "subagent_text",
            {
                **payload_base,
                "content": f"chunk-{index:03d} ",
            },
        )

    activity = registry.snapshot(thread_id)["activity"]
    activity_types = [item["type"] for item in activity]
    text_entries = [item for item in activity if item["type"] == "subagent_text"]

    assert activity_types[:3] == [
        "subagent_start",
        "subagent_tool_call",
        "subagent_tool_result",
    ]
    assert len(text_entries) == 1
    assert "chunk-249" in text_entries[0]["detail"]
    assert "chunk-000" not in text_entries[0]["detail"]


def test_webui_pending_run_coalesces_subagent_text_without_evicting_tools():
    channel = WebUIChannel(WebUIConfig())
    pending = _PendingRun(
        thread_id="thread-pending-subagent-text-retention",
        state={
            "messages": [],
            "subagents": [],
            "activity": [],
        },
        assistant_message_id="assistant-1",
    )
    payload_base = {
        "subagent": "research-agent",
        "instance_id": "research-agent:pending-retention",
    }

    channel._apply_subagent_event(
        pending,
        "subagent_tool_call",
        {
            **payload_base,
            "name": "execute",
            "args": {},
        },
    )
    channel._apply_subagent_event(
        pending,
        "subagent_tool_result",
        {
            **payload_base,
            "name": "execute",
            "content": "tool result",
            "success": True,
        },
    )
    for index in range(250):
        channel._apply_subagent_event(
            pending,
            "subagent_text",
            {
                **payload_base,
                "content": f"chunk-{index:03d} ",
            },
        )

    activity = pending.state["activity"]
    text_entries = [item for item in activity if item["type"] == "subagent_text"]

    assert [item["type"] for item in activity[:2]] == [
        "subagent_tool_call",
        "subagent_tool_result",
    ]
    assert len(text_entries) == 1
    assert "chunk-249" in text_entries[0]["detail"]
    assert "chunk-000" not in text_entries[0]["detail"]


def test_mark_run_finished_clears_live_subagents_not_activity():
    registry = ThreadRuntimeRegistry()
    thread_id = "thread-finish-live-subagents"
    registry.begin_run(thread_id)
    registry.apply_subagent_event(
        thread_id,
        "subagent_start",
        {
            "type": "subagent_start",
            "name": "research-agent",
            "description": "research",
        },
    )

    mark_run_finished(thread_id, registry=registry)

    state = registry.snapshot(thread_id)
    assert state["isRunning"] is False
    assert state["subagents"] == []
    assert [item["type"] for item in state["activity"]] == ["subagent_start"]
