"""Collect production tool definitions without invoking any of the tools."""

from pathlib import Path

from gear_agent.tools.registry import ToolRegistry
from tests import test_deepseek_integration as deepseek
from tests import test_exa as exa
from tests import test_firecrawl as firecrawl
from tests import test_rustxng as rustxng
from tests import test_treg_integration as treg


def schema_sets(root: Path) -> list[list[dict[str, object]]]:
    settings = [
        deepseek.config(root),
        firecrawl.settings(root, firecrawl.SEARCH + firecrawl.FETCH),
        treg.load(root, treg.config_text(treg.TREG_SEARCH, treg.TREG_FETCH), {'TREG_TOKEN': treg.TOKEN}),
        treg.load(root, treg.config_text(treg.TAVILY_SEARCH, treg.TAVILY_FETCH), {'TAVILY_API_KEY': 'fixture'}),
    ]
    groups = [deepseek.registry(config, root).schemas() for config in settings]
    _, exa_tools = exa.configured(root, exa.config_text(exa.SEARCH, exa.FETCH))
    _, rust_tools = rustxng.configured(root, rustxng.config_text('http://127.0.0.1:8080', ''), {})
    for tools in (exa_tools, rust_tools):
        groups.append(ToolRegistry(list(tools.values())).schemas())
    return groups

