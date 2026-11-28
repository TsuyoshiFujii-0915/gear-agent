from __future__ import annotations

from pathlib import Path

from gear_agent.config import ToolConfig, WebFetchConfig, WebSearchConfig
from gear_agent.rustxng_config import RustXNGSearchConfig
from gear_agent.rustxng_manager import RustXNGReadiness
from gear_agent.errors import gear_error
from gear_agent.tools.base import Tool
from gear_agent.tools.filesystem import FileReadTool, FileWriteTool
from gear_agent.tools.filesystem_search import GlobTool, GrepTool
from gear_agent.tools.patch import ApplyPatchTool
from gear_agent.tools.runtimes import ShellRuntime
from gear_agent.tools.shell import ShellTool
from gear_agent.tools.web_fetch import WebFetchTool
from gear_agent.tools.web_search import WebSearchTool
from gear_agent.tools.providers.factory import build_search_provider, build_fetch_provider
from gear_agent.tools.providers.deepseek import DeepSeekSearchTool, DeepSeekFetchTool
from gear_agent.tools.providers.urls import resolve_public_host


def build_configured_tools(
    config: ToolConfig,
    web_search_config: WebSearchConfig | RustXNGSearchConfig | None,
    web_fetch_config: WebFetchConfig | None,
    workspace: Path,
    shell_runtime: ShellRuntime,
    rustxng_manager: RustXNGReadiness | None = None,
) -> list[Tool]:
    """Builds model-callable tools enabled in config order.

    Args:
        config: Parsed tool availability configuration.
        web_search_config: Parsed provider configuration when web search is enabled.
        web_fetch_config: Parsed provider configuration when web fetch is enabled.
        workspace: Workspace root for file and shell tools.
        shell_runtime: Runtime used by the shell tool when enabled.
        rustxng_manager: Shared native lifecycle; omitted for standalone tool composition.

    Returns:
        Enabled tool instances in deterministic schema order.
    """

    tools: list[Tool] = []
    if config.shell_tool:
        tools.append(ShellTool(workspace, shell_runtime))
    if config.file_read:
        tools.append(FileReadTool(workspace))
    if config.file_write:
        tools.append(FileWriteTool(workspace))
    if config.apply_patch:
        tools.append(ApplyPatchTool(workspace))
    if config.glob:
        tools.append(GlobTool(workspace))
    if config.grep:
        tools.append(GrepTool(workspace))
    if config.web_search:
        if web_search_config is None:
            raise gear_error(
                "tool_config_invalid",
                "web_search tool is enabled but web search config is missing.",
                "tool_config",
                True,
                {"tool": "web_search"},
            )
        search_provider = build_search_provider(web_search_config, rustxng_manager)
        search_tool = DeepSeekSearchTool if web_search_config.provider == "deepseek" else WebSearchTool
        tools.append(search_tool(search_provider))
    if config.web_fetch:
        if web_fetch_config is None:
            raise gear_error(
                "tool_config_invalid",
                "web_fetch tool is enabled but web fetch config is missing.",
                "tool_config",
                True,
                {"tool": "web_fetch"},
            )
        fetch_provider = build_fetch_provider(web_fetch_config)
        fetch_tool = DeepSeekFetchTool if web_fetch_config.provider == "deepseek" else WebFetchTool
        tools.append(fetch_tool(fetch_provider, resolve_public_host))
    return tools
