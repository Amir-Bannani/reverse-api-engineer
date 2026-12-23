"""Google Antigravity SDK backend: spawns an Antigravity agent through `google-antigravity`."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
from typing import Any

from .agent_mode import AgentMode
from .base_engineer import BaseEngineer
from .tui import ClaudeUI
from .utils import get_app_dir

INSTALL_HELP = (
    "Antigravity SDK not installed. From source: uv sync --extra antigravity. "
    'Installed: pip install "reverse-api-engineer[antigravity]"'
)
API_KEY_HELP = (
    "GEMINI_API_KEY is not set in the environment. "
    "Create a key in Google AI Studio and export GEMINI_API_KEY before running."
)

logger = logging.getLogger(__name__)


def antigravity_installed() -> bool:
    """Return whether the optional `google-antigravity` package is importable."""
    try:
        return importlib.util.find_spec("google.antigravity") is not None
    except (ModuleNotFoundError, ValueError):
        return False


def antigravity_check() -> dict[str, str]:
    """`agent --dry-run` check: verify SDK installation and GEMINI_API_KEY presence."""
    name = "sdk:antigravity"
    if not antigravity_installed():
        return {"name": name, "status": "error", "message": INSTALL_HELP}
    if os.environ.get("GEMINI_API_KEY"):
        return {"name": name, "status": "ok", "message": "GEMINI_API_KEY present"}
    return {"name": name, "status": "warn", "message": API_KEY_HELP}


class AntigravityEngineer(BaseEngineer):
    """Runs API reverse engineering turns through the Google Antigravity Python SDK."""

    ui: ClaudeUI

    def __init__(
        self,
        run_id: str,
        har_path: Any,
        prompt: str,
        antigravity_model: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(run_id=run_id, har_path=har_path, prompt=prompt, **kwargs)
        self.scripts_dir, self.har_path = self.scripts_dir.absolute(), self.har_path.absolute()
        self.antigravity_model = antigravity_model or None
        self._tool_counter = 0

    def _browser_ready(self) -> bool:
        """Hook overridden by AgentMode in agent runs; engineer mode needs no browser."""
        return True

    def _browser_mcp_servers(self) -> list[Any]:
        """Hook overridden by AntigravityAutoEngineer in Step 4 to attach browser MCP servers."""
        return []

    def _run_prompts(self) -> tuple[str, str]:
        return self._build_prompts()

    def _fail(self, message: str) -> None:
        self.ui.error(message)
        self.message_store.save_error(message)

    def _build_config(self, system_prompt: str) -> Any:
        """Construct a `LocalAgentConfig` with write/shell capabilities enabled."""
        from google.antigravity import CapabilitiesConfig, LocalAgentConfig, types

        save_dir = get_app_dir() / "antigravity"
        save_dir.mkdir(parents=True, exist_ok=True)

        kwargs: dict[str, Any] = {
            "system_instructions": system_prompt,
            "capabilities": CapabilitiesConfig(),
            "workspaces": [str(self.scripts_dir)],
            "save_dir": str(save_dir),
            "compaction_config": types.CompactionConfig(token_threshold=60_000),
            "retry_config": types.RetryConfig(
                api_retry=types.ModelAPIRetryConfig(
                    max_retries=5,
                    initial_sleep_duration_ms=10_000,
                    exponential_multiplier=2.0,
                )
            ),
        }
        if self.antigravity_model:
            kwargs["model"] = self.antigravity_model

        mcp_servers = self._browser_mcp_servers()
        if mcp_servers:
            kwargs["mcp_servers"] = mcp_servers

        if self.resume_session:
            kwargs["conversation_id"] = self.resume_session
            kwargs["session_continuation_mode"] = types.SessionContinuationMode.RESUME

        return LocalAgentConfig(**kwargs)

    async def analyze_and_generate(self) -> dict[str, Any] | None:
        self.ui.header(self.run_id, self.prompt, self.antigravity_model, self.sdk, mode=self.mode)
        self.ui.start_analysis()
        if not self._browser_ready():
            return None
        system_prompt, user_message = self._run_prompts()
        return await self._converse(system_prompt, user_message)

    async def _converse(self, system_prompt: str, brief: str) -> dict[str, Any] | None:
        """Run the opening turn and any follow-ups inside one Antigravity Agent session."""
        if not antigravity_installed():
            self._fail(INSTALL_HELP)
            return None

        if not os.environ.get("GEMINI_API_KEY"):
            self._fail(API_KEY_HELP)
            return None

        from google.antigravity import Agent

        last_result: dict[str, Any] | None = None
        try:
            config = self._build_config(system_prompt)
            async with Agent(config) as agent:
                self._record_session(getattr(agent, "conversation_id", None))
                message = await self._opening_message(brief)
                if not message:
                    return {}
                while message:
                    result = await self._turn(agent, message)
                    if result is not None:
                        last_result = result
                    elif last_result is None:
                        return None
                    message = await self._prompt_follow_up()
                    if message:
                        self.message_store.save_prompt(message)
                return last_result
        except (asyncio.CancelledError, KeyboardInterrupt) as exc:
            exc.partial_result = last_result  # type: ignore[union-attr]
            raise
        except Exception as exc:
            logger.debug("Antigravity run failed", exc_info=True)
            self._fail(str(exc) or type(exc).__name__)
            return None

    async def _turn(self, agent: Any, message: str) -> dict[str, Any] | None:
        """Send one prompt and stream tokens, thoughts, and tool calls into RAE's UI."""
        response = await agent.chat(message)
        self._record_session(getattr(agent, "conversation_id", None))

        async def _stream_tokens() -> list[str]:
            chunks: list[str] = []
            async for token in response:
                text = str(token)
                if text:
                    chunks.append(text)
                    self.ui.stream_text(text)
            return chunks

        async def _stream_thoughts() -> None:
            thoughts = getattr(response, "thoughts", None)
            if thoughts is None:
                return
            async for thought in thoughts:
                text = str(thought)
                if text:
                    self.ui.stream_thinking(text)

        async def _stream_tool_calls() -> None:
            calls = getattr(response, "tool_calls", None)
            if calls is None:
                return
            async for call in calls:
                self._on_tool_call(call)

        try:
            results = await asyncio.gather(
                _stream_tokens(),
                _stream_thoughts(),
                _stream_tool_calls(),
            )
        finally:
            self._record_session(getattr(agent, "conversation_id", None))
        full_text = "".join(results[0]).strip()
        if full_text:
            self.message_store.save_thinking(full_text)

        return self._finished()

    def _on_tool_call(self, call: Any) -> None:
        """Record a single typed ToolCall event from `response.tool_calls`."""
        self._tool_counter += 1
        call_id = str(getattr(call, "id", None) or f"agy-{self._tool_counter}")
        name = str(getattr(call, "name", "tool"))
        raw_args = getattr(call, "args", None)
        args = dict(raw_args) if isinstance(raw_args, dict) else {}

        self.ui.tool_start(name, args, call_id=call_id)
        self.message_store.save_tool_start(name, args, call_id=call_id)

        result = getattr(call, "result", None)
        failed = bool(getattr(call, "error", None))
        output = str(getattr(call, "error", None) or result) if (failed or result is not None) else None
        self.ui.tool_result(name, failed, output, call_id=call_id)
        self.message_store.save_tool_result(name, failed, output, call_id=call_id)

    def _finished(self) -> dict[str, Any]:
        """Report completion and persist the result for the CLI and session history."""
        filename = self._get_client_filename()
        script_path = str(self.scripts_dir / filename)
        local_path = str(self.local_scripts_dir / filename) if self.local_scripts_dir else None
        self.ui.success(script_path, local_path)
        self._report_usage()
        result = {"script_path": script_path, "usage": dict(self.usage_metadata)}
        self.message_store.save_result(result)
        return result


class AntigravityAutoEngineer(AgentMode, AntigravityEngineer):
    """Agent mode on the Google Antigravity SDK.

    Inherits ``_browser_ready()``, ``_run_prompts()``, and ``_browser_server()``
    from ``AgentMode`` (first in the MRO), then attaches the browser MCP server
    to ``LocalAgentConfig.mcp_servers`` via ``types.McpStdioServer``.
    """

    def _browser_mcp_servers(self) -> list[Any]:
        server = self._browser_server()
        if server is None:
            # agent-browser runs from the shell CLI; no MCP server needed.
            return []
        from google.antigravity import types

        command = server.command()
        return [
            types.McpStdioServer(
                name=server.name,
                command=command[0],
                args=command[1:],
            )
        ]
