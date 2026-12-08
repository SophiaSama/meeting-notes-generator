"""Backward-compatible root shim for ``meeting_notes.mcp_server``."""

from __future__ import annotations

import sys

import meeting_notes.mcp_server as _impl
from meeting_notes.mcp_server import *  # noqa: F401, F403
from meeting_notes.mcp_server import (
    ProxyDefaults,
    _default_reasoning_effort,
    _extract_clean_minutes_body,
    _extract_minutes_source_stem,
    _latest_minutes_path,
    _llm,
    _minutes_dir,
    _notes,
    _parse_minutes_document,
    _pipeline,
    _resolve_llm_params,
    _resolve_minutes_file_path,
    _resolve_minutes_screenshots_dir,
    _resolve_obsidian_tool_inputs,
    _video,
    main,
    mcp,
)

if __name__ == "__main__":
    main()
else:
    sys.modules[__name__] = _impl
