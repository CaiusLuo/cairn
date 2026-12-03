"""Opt-in public web search and page reading.

The host config decides whether these tools exist; importing this package never
grants a network capability by itself.
"""

from cairn.integrations.search.tools import (
    MAX_WEB_SOURCES,
    SEARCH_POLICY,
    SearchOptions,
    build_search_tools,
)

__all__ = [
    "MAX_WEB_SOURCES",
    "SEARCH_POLICY",
    "SearchOptions",
    "build_search_tools",
]
