"""Tests for the Google Antigravity SDK backend (engineer and agent modes)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from reverse_api.antigravity_engineer import (
    API_KEY_HELP,
    INSTALL_HELP,
    AntigravityAutoEngineer,
    AntigravityEngineer,
    antigravity_check,
)
from reverse_api.sdks import SDKS, sdk_for


class _FakeToolCall:
    def __init__(self, call_id: str, name: str, args: dict[str, Any], result: str | None = None, error: str | None = None) -> None:
        self.id = call_id
        self.name = name
        self.args = args
        self.result = result
        self.error = error


class _FakeResponse:
    def __init__(self, tokens: list[str], thoughts: list[str], tool_calls: list[_FakeToolCall]) -> None:
        self._tokens = tokens
        self._thoughts = thoughts
        self._tool_calls = tool_calls

    def __aiter__(self) -> _FakeResponse:
        self._idx = 0
        return self

    async def __anext__(self) -> str:
        if self._idx >= len(self._tokens):
            raise StopAsyncIteration
        val = self._tokens[self._idx]
        self._idx += 1
        return val

    @property
    async def thoughts(self) -> Any:
        for item in self._thoughts:
            yield item

    @property
    async def tool_calls(self) -> Any:
        for item in self._tool_calls:
            yield item


def _install_fake_antigravity(monkeypatch: pytest.MonkeyPatch, response: _FakeResponse | None = None) -> dict[str, Any]:
    """Register a lightweight fake `google.antigravity` package in `sys.modules`."""
    captured: dict[str, Any] = {}

    google_mod = types.ModuleType("google")
    ag_mod = types.ModuleType("google.antigravity")
    ag_types_mod = types.ModuleType("google.antigravity.types")

    class FakeCapabilitiesConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeLocalAgentConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            captured["config"] = self

    class FakeMcpStdioServer:
        def __init__(self, name: str, command: str, args: list[str]) -> None:
            self.name = name
            self.command = command
            self.args = args

    class FakeSessionContinuationMode:
        RESUME = "resume"
        CREATE_OR_RESUME = "create_or_resume"
        CREATE_ONLY = "create_only"

    class FakeAgent:
        def __init__(self, config: Any) -> None:
            self.config = config
            self.conversation_id = config.kwargs.get("conversation_id") or "conv_123"
            captured["agent"] = self

        async def __aenter__(self) -> FakeAgent:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def chat(self, message: str) -> _FakeResponse:
            captured["message"] = message
            return response or _FakeResponse([], [], [])

    class FakeCompactionConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeModelAPIRetryConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeRetryConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    ag_types_mod.McpStdioServer = FakeMcpStdioServer  # type: ignore[attr-defined]
    ag_types_mod.SessionContinuationMode = FakeSessionContinuationMode  # type: ignore[attr-defined]
    ag_types_mod.CompactionConfig = FakeCompactionConfig  # type: ignore[attr-defined]
    ag_types_mod.ModelAPIRetryConfig = FakeModelAPIRetryConfig  # type: ignore[attr-defined]
    ag_types_mod.RetryConfig = FakeRetryConfig  # type: ignore[attr-defined]
    ag_mod.Agent = FakeAgent  # type: ignore[attr-defined]
    ag_mod.LocalAgentConfig = FakeLocalAgentConfig  # type: ignore[attr-defined]
    ag_mod.CapabilitiesConfig = FakeCapabilitiesConfig  # type: ignore[attr-defined]
    ag_mod.types = ag_types_mod  # type: ignore[attr-defined]
    google_mod.antigravity = ag_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", google_mod)
    monkeypatch.setitem(sys.modules, "google.antigravity", ag_mod)
    monkeypatch.setitem(sys.modules, "google.antigravity.types", ag_types_mod)
    return captured


def test_sdk_registry_loads_antigravity_classes() -> None:
    spec = sdk_for("antigravity")
    assert spec is SDKS["antigravity"]
    assert spec.key_env == "GEMINI_API_KEY"
    assert spec.engineer_class() is AntigravityEngineer
    assert spec.agent_class() is AntigravityAutoEngineer


def test_antigravity_check_states(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("reverse_api.antigravity_engineer.antigravity_installed", lambda: False)
    res = antigravity_check()
    assert res["status"] == "error"
    assert res["message"] == INSTALL_HELP

    monkeypatch.setattr("reverse_api.antigravity_engineer.antigravity_installed", lambda: True)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res = antigravity_check()
    assert res["status"] == "warn"
    assert res["message"] == API_KEY_HELP

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    res = antigravity_check()
    assert res["status"] == "ok"


@pytest.mark.asyncio
async def test_engineer_fails_when_sdk_or_key_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    har = tmp_path / "recording.har"
    har.write_text('{"log":{"entries":[]}}', encoding="utf-8")

    eng = AntigravityEngineer(
        run_id="run-1",
        har_path=har,
        prompt="build client",
        output_dir=str(tmp_path),
        enable_sync=False,
    )
    eng.ui = MagicMock()
    eng.message_store = MagicMock()

    monkeypatch.setattr("reverse_api.antigravity_engineer.antigravity_installed", lambda: False)
    assert await eng.analyze_and_generate() is None
    eng.ui.error.assert_called_with(INSTALL_HELP)

    eng.ui.error.reset_mock()
    monkeypatch.setattr("reverse_api.antigravity_engineer.antigravity_installed", lambda: True)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert await eng.analyze_and_generate() is None
    eng.ui.error.assert_called_with(API_KEY_HELP)


@pytest.mark.asyncio
async def test_engineer_streams_tokens_thoughts_and_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    har = tmp_path / "recording.har"
    har.write_text('{"log":{"entries":[]}}', encoding="utf-8")

    fake_response = _FakeResponse(
        tokens=["Hello ", "world"],
        thoughts=["Inspecting HAR..."],
        tool_calls=[_FakeToolCall("tc_1", "run_command", {"cmd": "python client.py"}, result="ok")],
    )
    captured = _install_fake_antigravity(monkeypatch, response=fake_response)

    monkeypatch.setattr("reverse_api.antigravity_engineer.antigravity_installed", lambda: True)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    eng = AntigravityEngineer(
        run_id="run-stream",
        har_path=har,
        prompt="reverse api",
        antigravity_model="gemini-4-hydrogen",
        output_dir=str(tmp_path),
        enable_sync=False,
        interactive=False,
    )
    eng.ui = MagicMock()
    eng.message_store = MagicMock()

    result = await eng.analyze_and_generate()
    assert result is not None
    assert "script_path" in result
    assert captured["config"].kwargs["model"] == "gemini-4-hydrogen"
    eng.ui.stream_text.assert_any_call("Hello ")
    eng.ui.stream_text.assert_any_call("world")
    eng.ui.stream_thinking.assert_called_once_with("Inspecting HAR...")
    eng.ui.tool_start.assert_called_once_with("run_command", {"cmd": "python client.py"}, call_id="tc_1")
    eng.ui.tool_result.assert_called_once_with("run_command", False, "ok", call_id="tc_1")
    eng.message_store.save_result.assert_called_once()


def test_auto_engineer_browser_mcp_servers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_antigravity(monkeypatch)

    # agent-browser CLI mode attaches no MCP server
    cli_eng = AntigravityAutoEngineer(
        run_id="run-cli",
        prompt="browse",
        output_dir=str(tmp_path),
        agent_provider="agent-browser",
        enable_sync=False,
    )
    assert cli_eng._browser_mcp_servers() == []

    # auto (Playwright MCP) attaches McpStdioServer
    pw_eng = AntigravityAutoEngineer(
        run_id="run-pw",
        prompt="browse",
        output_dir=str(tmp_path),
        agent_provider="auto",
        headless=True,
        enable_sync=False,
    )
    monkeypatch.setattr("reverse_api.node_packages.node_command", lambda pkg, args: ["node", pkg, *args])
    servers = pw_eng._browser_mcp_servers()
    assert len(servers) == 1
    assert servers[0].name == "playwright"
    assert servers[0].command == "node"


@pytest.mark.asyncio
async def test_engineer_records_and_resumes_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    har = tmp_path / "recording.har"
    har.write_text('{"log":{"entries":[]}}', encoding="utf-8")

    captured = _install_fake_antigravity(monkeypatch)
    monkeypatch.setattr("reverse_api.antigravity_engineer.antigravity_installed", lambda: True)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    # Fresh run records conversation_id
    recorded: list[str] = []
    eng = AntigravityEngineer(
        run_id="run-new",
        har_path=har,
        prompt="reverse api",
        output_dir=str(tmp_path),
        enable_sync=False,
        interactive=False,
    )
    eng.on_session = recorded.append
    eng.ui = MagicMock()
    eng.message_store = MagicMock()
    assert await eng.analyze_and_generate() is not None
    assert recorded == ["conv_123"]
    assert "conversation_id" not in captured["config"].kwargs
    assert captured["config"].kwargs["save_dir"].endswith("antigravity")
    assert captured["config"].kwargs["workspaces"] == [str(eng.scripts_dir)]
    assert captured["config"].kwargs["compaction_config"].kwargs["token_threshold"] == 60_000
    assert captured["config"].kwargs["retry_config"].kwargs["api_retry"].kwargs["max_retries"] == 5

    # Resumed run passes conversation_id + SessionContinuationMode.RESUME
    resumed_recorded: list[str] = []
    resumed = AntigravityEngineer(
        run_id="run-resumed",
        har_path=har,
        prompt="continue",
        output_dir=str(tmp_path),
        enable_sync=False,
        interactive=False,
    )
    resumed.resume_session = "conv_123"
    resumed.on_session = resumed_recorded.append
    resumed.ui = MagicMock()
    resumed.message_store = MagicMock()
    assert await resumed.analyze_and_generate() is not None
    assert captured["config"].kwargs["conversation_id"] == "conv_123"
    assert captured["config"].kwargs["session_continuation_mode"] == "resume"
    assert resumed_recorded == []
