"""
MCP Server for Meeting Notes Helper.

Exposes the meeting-notes pipeline and artifact browsing as MCP tools and
resources so that any MCP-compatible client
(e.g. Claude Desktop, VS Code Copilot) can drive the workflow
programmatically.

Run with:
    meeting-notes-mcp               # stdio transport (default for MCP clients)
    meeting-notes-mcp --sse         # SSE transport on http://localhost:8000/sse
    python mcp_server.py            # backward-compatible root entrypoint
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Bootstrap the runtime (loads .env, sets proxy env vars, etc.)
# ---------------------------------------------------------------------------
from meeting_notes.bootstrap import (
    ProxyDefaults,
    default_obsidian_vault_path,
    minutes_dir as get_minutes_dir,
    setup_runtime_environment,
)

setup_runtime_environment()

# ---------------------------------------------------------------------------
# Instantiate shared services (same wiring as the Gradio app)
# ---------------------------------------------------------------------------
from meeting_notes.llm import LLMService
from meeting_notes.notes import NotesService
from meeting_notes.pipeline import PipelineService
from meeting_notes.video import VideoService

_llm = LLMService()
_video = VideoService(_llm)
_notes = NotesService()
_pipeline = PipelineService(_llm, _video, _notes)

# ---------------------------------------------------------------------------
# Create the MCP server
# ---------------------------------------------------------------------------
mcp = FastMCP(
    "meeting-notes-helper",
    instructions=(
        "Turn meeting recordings or transcripts into structured notes "
        "and HTML reports."
    ),
)


def _minutes_dir() -> Path:
    return get_minutes_dir()


def _latest_minutes_path() -> Path | None:
    minutes_dir = _minutes_dir()
    if not minutes_dir.exists():
        return None
    candidates = [p for p in minutes_dir.glob("*.minutes.md") if p.is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: (p.stat().st_mtime_ns, p.name))

# ---------------------------------------------------------------------------
# Helper: resolve LLM connection params from args or env defaults
# ---------------------------------------------------------------------------


def _resolve_llm_params(
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> dict:
    """Fill in blanks from environment / .env defaults."""
    defaults = ProxyDefaults.from_env()
    return {
        "base_url": (base_url or "").strip() or defaults.base_url,
        "api_key": (api_key or "").strip() or defaults.api_key,
        "model": (model or "").strip() or defaults.model,
    }


# ===================================================================
# TOOLS
# ===================================================================


@mcp.tool()
def test_llm_connection(
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Test the LLM provider connection.

    All parameters are optional — values fall back to .env / environment
    defaults when omitted. `reasoning_effort` (none/minimal/low/medium/high)
    sends {"reasoning": {"effort": ...}}; it is dropped silently if rejected.
    """
    p = _resolve_llm_params(base_url, api_key, model)
    if reasoning_effort is not None:
        p["reasoning_effort"] = reasoning_effort
    return _llm.test_connection(**p)


@mcp.tool()
def generate_meeting_notes(
    video_path: str | None = None,
    transcript_path: str | None = None,
    notes_style: str = "Executive Summary",
    output_language: str = "English",
    interval_seconds: int = 30,
    max_frames: int = 8,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Generate structured meeting notes from a video recording or transcript file.

    Provide either `video_path` (absolute path to a local video file) or
    `transcript_path` (absolute path to a plain-text transcript).  When a
    video is supplied the pipeline extracts screenshots, transcribes audio,
    and generates multimodal notes.  When only a transcript is supplied,
    video processing is skipped.

    Available `notes_style` values:
      - "Executive Summary" (default)
      - "Detailed Notes"
      - "Action Items Focus"
      - "Technical Minutes"

    Optional `reasoning_effort`: "none", "minimal", "low", "medium", "high".
    When set (other than "none"), {"reasoning": {"effort": ...}} is sent to the
    model and silently dropped if the model rejects it. Omit to use the
    environment default (LLM_REASONING_EFFORT / LLM_REASONING_CONTROL_EXTRA_BODY).

    Returns a JSON object with keys: markdown_notes, html_path, minutes_path,
    evidence_path, screenshots_dir, and screenshots_count.
    """
    if not video_path and not transcript_path:
        return "Error: provide either video_path or transcript_path."

    p = _resolve_llm_params(base_url, api_key, model)

    try:
        pipeline_result = _pipeline.run_pipeline(
            video_file=video_path,
            base_url=p["base_url"],
            api_key=p["api_key"],
            model=p["model"],
            interval_seconds=interval_seconds,
            max_frames=max_frames,
            notes_style=notes_style,
            output_language=output_language,
            transcript_file=transcript_path,
            reasoning_effort=reasoning_effort or _default_reasoning_effort(),
            progress=None,
        )
        thumbnails, markdown_notes, html_notes, html_path = pipeline_result
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"

    # Find the minutes file that was just written
    latest = _latest_minutes_path()
    minutes_path_str = str(latest) if latest else ""

    meeting_ctx = getattr(pipeline_result, "meeting_context", None)
    evidence_path_str = ""
    screenshots_dir_val: str | None = None
    if isinstance(meeting_ctx, dict):
        if meeting_ctx.get("evidence_path"):
            evidence_path_str = str(meeting_ctx["evidence_path"])
        raw_shots_dir = meeting_ctx.get("screenshots_dir")
        screenshots_dir_val = str(raw_shots_dir) if raw_shots_dir else None

    if not evidence_path_str and latest is not None:
        candidate_evidence = _evidence_path_for_minutes(latest)
        if candidate_evidence.is_file():
            evidence_path_str = str(candidate_evidence)
            if screenshots_dir_val is None:
                try:
                    ev_data = json.loads(candidate_evidence.read_text(encoding="utf-8"))
                    if isinstance(ev_data, dict) and ev_data.get("screenshots_dir"):
                        screenshots_dir_val = str(ev_data["screenshots_dir"])
                except (OSError, json.JSONDecodeError):
                    pass

    result = {
        "markdown_notes": markdown_notes,
        "html_path": html_path,
        "minutes_path": minutes_path_str,
        "evidence_path": evidence_path_str,
        "screenshots_dir": screenshots_dir_val,
        "screenshots_count": len(thumbnails) if thumbnails else 0,
    }
    return json.dumps(result, indent=2, default=str)


@mcp.tool()
def list_meeting_minutes() -> str:
    """List all saved meeting-minutes files under artifacts/meeting_minutes/.

    Returns a JSON array of objects with name, path, size_kb, and modified_at.
    """
    minutes_dir = _minutes_dir()
    if not minutes_dir.exists():
        return json.dumps([])

    entries = []
    for p in sorted(minutes_dir.glob("*.minutes.md"), key=lambda x: x.stat().st_mtime, reverse=True):
        stat = p.stat()
        entries.append({
            "name": p.name,
            "path": str(p),
            "size_kb": round(stat.st_size / 1024, 1),
            "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
        })
    return json.dumps(entries, indent=2)


@mcp.tool()
def get_meeting_minutes(minutes_file: str) -> str:
    """Read and return the full content of a meeting-minutes markdown file.

    `minutes_file` can be an absolute path or just the filename (resolved
    relative to artifacts/meeting_minutes/).
    """
    path = Path(minutes_file)
    if not path.is_absolute():
        path = _minutes_dir() / path
    if not path.exists():
        return f"Error: file not found: {path}"
    return path.read_text(encoding="utf-8")


@mcp.tool()
def get_latest_meeting_minutes() -> str:
    """Return the content of the most recently generated meeting-minutes file."""
    latest = _latest_minutes_path()
    if latest is None:
        return "No meeting minutes found."
    return latest.read_text(encoding="utf-8")


@mcp.tool()
def list_note_styles() -> str:
    """Return the available note-generation styles and their descriptions."""
    return json.dumps(_notes.STYLE_GUIDES, indent=2)


@mcp.tool()
def get_video_info(video_path: str) -> str:
    """Return metadata (duration, resolution, size) for a local video file."""
    try:
        info = _video.get_video_info(video_path)
        return json.dumps(info, indent=2, default=str)
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


@mcp.tool()
def get_meeting_evidence(minutes_file: str | None = None) -> str:
    """Load persisted Transcript and Screenshot OCR evidence for saved Meeting Notes.

    Resolves `minutes_file` (an absolute path or a filename under
    `artifacts/meeting_minutes/`), or defaults to the most recent saved
    Meeting Notes artifact when omitted. Reads the sidecar `<stem>.evidence.json`
    file, hydrates `transcript_text` from `transcript_path` when stored
    externally, and returns structured JSON containing the Transcript text,
    Screenshot OCR metadata, and Screenshot file paths (or an `"Error: ..."`
    message when Meeting Notes or evidence cannot be found).
    """
    has_explicit = minutes_file is not None and bool(str(minutes_file).strip())
    if has_explicit:
        resolved = _resolve_minutes_file_path(str(minutes_file))
        if resolved.name.lower().endswith(".evidence.json"):
            evidence_path = resolved
            stem = resolved.name[: -len(".evidence.json")]
            minutes_path = resolved.with_name(f"{stem}.minutes.md")
        else:
            minutes_path = resolved
            evidence_path = _evidence_path_for_minutes(minutes_path)
            if not evidence_path.is_file() and evidence_path.parent != _minutes_dir():
                fallback = _minutes_dir() / evidence_path.name
                if fallback.is_file():
                    evidence_path = fallback
        if not minutes_path.exists() and not evidence_path.exists():
            return f"Error: FileNotFoundError: Meeting Notes file not found: {minutes_path}"
        if not evidence_path.is_file():
            return (
                f"Error: FileNotFoundError: Persisted evidence file not found for "
                f"{minutes_path.name} (expected {evidence_path})."
            )
    else:
        latest = _latest_minutes_path()
        if latest is None:
            return "Error: FileNotFoundError: No Meeting Notes found."
        minutes_path = latest
        evidence_path = _evidence_path_for_minutes(minutes_path)
        if not evidence_path.is_file():
            return (
                f"Error: FileNotFoundError: Persisted evidence file not found for "
                f"{minutes_path.name} (expected {evidence_path})."
            )

    try:
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return f"Error: {type(e).__name__}: Failed to read evidence file {evidence_path}: {e}"

    if not isinstance(evidence, dict):
        return f"Error: ValueError: Evidence file {evidence_path} must contain a JSON object."

    transcript_text = evidence.get("transcript_text")
    transcript_path_raw = evidence.get("transcript_path")
    if (transcript_text is None or not str(transcript_text).strip()) and transcript_path_raw:
        tx_path = Path(str(transcript_path_raw)).expanduser()
        if not tx_path.is_absolute():
            candidate_tx = evidence_path.parent / tx_path
            if candidate_tx.is_file():
                tx_path = candidate_tx
        if tx_path.is_file():
            try:
                evidence["transcript_text"] = tx_path.read_text(
                    encoding="utf-8", errors="replace"
                )
            except OSError as e:
                return f"Error: {type(e).__name__}: Failed to read transcript file {tx_path}: {e}"
        else:
            evidence["transcript_warning"] = f"Transcript file not found at {tx_path}"

    evidence.setdefault("evidence_path", str(evidence_path))
    if minutes_path.is_file():
        evidence.setdefault("minutes_path", str(minutes_path))

    return json.dumps(evidence, indent=2, default=str)


@mcp.tool()
def recommend_capture_settings(recording_path: str) -> str:
    """Recommend Screenshot capture settings for a local Recording.

    Probes the Recording metadata (`duration`, `resolution`) and computes
    recommended Screenshot `interval_seconds`, `max_frames`, and payload-budget
    guidance so multimodal Meeting Notes requests stay within the configured
    Provider request-size limit. Returns structured JSON, or an `"Error: ..."`
    message if the Recording is missing or unreadable.
    """
    raw_path = (recording_path or "").strip()
    if not raw_path:
        return "Error: ValueError: recording_path is required."

    path = Path(raw_path).expanduser()
    if not path.exists():
        return f"Error: FileNotFoundError: Recording not found: {path}"
    if not path.is_file():
        return f"Error: ValueError: recording_path is not a file: {path}"

    try:
        info = _video.get_video_info(str(path))
        duration = float(info.get("duration") or 0.0)
        if duration <= 0:
            return (
                "Error: ValueError: Recording duration is zero or could not be "
                f"determined for {path}."
            )
        resolution = str(info.get("resolution") or "")
        recommendation = _pipeline.recommend_capture_settings(
            duration_seconds=duration,
            resolution=resolution,
        )
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"

    duration_str = str(info.get("duration_str") or _video.format_duration(duration))
    estimated_bytes = int(recommendation["estimated_request_bytes"])
    budget_bytes = int(recommendation["budget_bytes"])
    estimated_mb = round(estimated_bytes / 1_048_576, 2)
    budget_mb = round(budget_bytes / 1_048_576, 2)
    interval_seconds = int(recommendation["interval_seconds"])
    max_frames = int(recommendation["max_frames"])

    payload = {
        "recording_path": str(path),
        "filename": str(info.get("filename") or path.name),
        "duration_seconds": round(duration, 2),
        "duration_str": duration_str,
        "resolution": resolution,
        "interval_seconds": interval_seconds,
        "max_frames": max_frames,
        "max_screenshots": max_frames,
        "estimated_request_bytes": estimated_bytes,
        "budget_bytes": budget_bytes,
        "frame_request_bytes": int(recommendation["frame_request_bytes"]),
        "estimated_request_mb": estimated_mb,
        "budget_mb": budget_mb,
        "payload_budget_guidance": (
            f"Recommended capture settings: every {interval_seconds}s, up to "
            f"{max_frames} Screenshots for a {duration_str} Recording. "
            f"Estimated Meeting Notes request: {estimated_mb:.2f} MB of "
            f"{budget_mb:.2f} MB payload budget."
        ),
    }
    return json.dumps(payload, indent=2, default=str)


def _default_reasoning_effort() -> str | None:
    """Env default for MCP calls: only applied when LLM_REASONING_EFFORT is set."""
    if not os.getenv("LLM_REASONING_EFFORT", "").strip():
        return None
    return ProxyDefaults.from_env().reasoning_effort


# ---------------------------------------------------------------------------
# Helpers: Obsidian vault export & .minutes.md artifact parsing
# ---------------------------------------------------------------------------

_KNOWN_MINUTES_METADATA_KEYS = frozenset({
    "source_video",
    "source_transcript",
    "transcript_file",
    "transcript_manifest",
    "ocr_available",
    "screenshot_interval_seconds",
    "max_screenshots",
    "screenshots_captured",
    "generated_at",
    "generated",
    "source",
    "model",
    "language",
})
_MINUTES_METADATA_LINE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*):\s*(.*)$")
_MARKDOWN_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_FENCE_OPEN_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
_INTERNAL_BODY_SCREENSHOT_RE = re.compile(
    r"!\[[^\]]*\]\((?:\./)?(?:artifacts/meeting_minutes/)?images/([^)\n]+?)/screenshot_\d+\.(?:jpg|jpeg|png)\)",
    flags=re.IGNORECASE,
)
_SCREENSHOT_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})


def _parse_minutes_document(raw_text: str) -> tuple[str, dict[str, str]]:
    """Strip internal `.minutes.md` header metadata and trailing alignment checks.

    Only removes the `# Meeting Minutes` heading and its contiguous `key: value`
    metadata block when `# Meeting Minutes` is the first non-blank line, and only
    removes `## Screenshot Alignment Checks` when it appears as a trailing
    section outside fenced code blocks.
    """
    normalized = (
        (raw_text or "")
        .lstrip("\ufeff")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    lines = normalized.split("\n")

    idx = 0
    while idx < len(lines) and not lines[idx].strip():
        idx += 1

    metadata: dict[str, str] = {}
    if idx < len(lines) and lines[idx].strip() == "# Meeting Minutes":
        idx += 1
        while idx < len(lines) and not lines[idx].strip():
            idx += 1

        while idx < len(lines):
            stripped = lines[idx].strip()
            if not stripped:
                break
            match = _MINUTES_METADATA_LINE_RE.match(stripped)
            if not match:
                break
            key = match.group(1)
            if (
                key.lower() not in _KNOWN_MINUTES_METADATA_KEYS
                and not re.fullmatch(r"[a-z]+_[a-z0-9_]+", key)
            ):
                break
            metadata[key.lower()] = match.group(2).strip()
            idx += 1

        while idx < len(lines) and not lines[idx].strip():
            idx += 1

        remaining_lines = lines[idx:]
    else:
        remaining_lines = lines

    fence_char = ""
    fence_len = 0
    alignment_idx: int | None = None

    for line_idx, line in enumerate(remaining_lines):
        stripped = line.strip()
        if not fence_char:
            fence_match = _FENCE_OPEN_RE.match(line)
            if fence_match:
                fence_char = fence_match.group(1)[0]
                fence_len = len(fence_match.group(1))
                continue
        else:
            if stripped and set(stripped) == {fence_char} and len(stripped) >= fence_len:
                fence_char = ""
                fence_len = 0
            continue

        heading_match = _MARKDOWN_HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            heading_text = heading_match.group(2).rstrip("#").strip().lower()
            if level == 2 and heading_text == "screenshot alignment checks":
                alignment_idx = line_idx
            elif alignment_idx is not None and level <= 2:
                alignment_idx = None

    if alignment_idx is not None:
        remaining_lines = remaining_lines[:alignment_idx]

    clean_body = "\n".join(remaining_lines).strip()
    return clean_body, metadata


def _extract_clean_minutes_body(raw_text: str) -> str:
    """Return clean Markdown Meeting Notes extracted from a `.minutes.md` document."""
    clean_body, _ = _parse_minutes_document(raw_text)
    return clean_body


def _strip_minutes_suffix(name: str) -> str:
    """Strip `.minutes.md` (case-insensitive) or standard file suffix from a filename."""
    cleaned = name.strip()
    if cleaned.lower().endswith(".minutes.md"):
        return cleaned[: -len(".minutes.md")].strip()
    return Path(cleaned).stem.strip()


def _resolve_minutes_file_path(minutes_file: str) -> Path:
    """Resolve `minutes_file` as absolute, under `_minutes_dir()`, or cwd-relative."""
    raw = Path(minutes_file.strip()).expanduser()
    if raw.is_absolute():
        return raw

    in_minutes_dir = _minutes_dir() / raw
    if in_minutes_dir.exists():
        return in_minutes_dir
    if raw.exists():
        return raw
    return in_minutes_dir


def _evidence_path_for_minutes(minutes_path: Path) -> Path:
    """Return the sidecar `.evidence.json` path alongside a `.minutes.md` artifact."""
    name = minutes_path.name
    if name.lower().endswith(".minutes.md"):
        stem = name[: -len(".minutes.md")]
        return minutes_path.with_name(f"{stem}.evidence.json")
    if name.lower().endswith(".evidence.json"):
        return minutes_path
    return minutes_path.with_suffix(".evidence.json")


def _metadata_source_stem(metadata: dict[str, str]) -> str:
    """Extract stem from `source_video`, `source_transcript`, or `source` metadata."""
    for key in ("source_video", "source_transcript", "source"):
        val = (metadata.get(key) or "").strip()
        if val:
            name = Path(val).name
            stem = name.rsplit(".", 1)[0].strip() if "." in name else name.strip()
            if stem:
                return stem
    return ""


def _extract_minutes_source_stem(minutes_path: Path, metadata: dict[str, str]) -> str:
    """Derive source stem from `.minutes.md` metadata or filename (stripping `.minutes.md`)."""
    meta_stem = _metadata_source_stem(metadata)
    if meta_stem:
        return meta_stem
    file_stem = _strip_minutes_suffix(minutes_path.name)
    return file_stem or "meeting"


def _resolve_minutes_screenshots_dir(
    minutes_path: Path,
    body: str,
    metadata: dict[str, str],
    source_stem: str,
) -> str | None:
    """Auto-discover the `images/<stem>` Screenshot directory for a `.minutes.md` file."""
    body_stems: list[str] = []
    for match in _INTERNAL_BODY_SCREENSHOT_RE.finditer(body or ""):
        decoded = unquote(match.group(1)).strip()
        if (
            not decoded
            or decoded in {".", ".."}
            or "\x00" in decoded
            or "/" in decoded
            or "\\" in decoded
            or ".." in decoded
        ):
            continue
        if decoded not in body_stems:
            body_stems.append(decoded)

    # Transcript-only artifacts without source_video and without Screenshot links have no images dir.
    if (
        metadata.get("source_transcript")
        and not metadata.get("source_video")
        and not body_stems
    ):
        return None

    candidate_stems: list[str] = []
    for stem in [
        *body_stems,
        _metadata_source_stem(metadata),
        _strip_minutes_suffix(minutes_path.name),
        source_stem.strip(),
    ]:
        if stem and stem not in candidate_stems:
            candidate_stems.append(stem)

    base_dirs: list[Path] = []
    for base in (minutes_path.parent / "images", _minutes_dir() / "images"):
        if base not in base_dirs:
            base_dirs.append(base)

    for base_dir in base_dirs:
        if not base_dir.is_dir():
            continue
        base_resolved = base_dir.resolve()
        for stem in candidate_stems:
            candidate = base_dir / stem
            if not candidate.is_dir():
                continue
            try:
                if candidate.resolve().parent != base_resolved:
                    continue
                has_screenshots = any(
                    item.is_file() and item.suffix.lower() in _SCREENSHOT_IMAGE_EXTENSIONS
                    for item in candidate.iterdir()
                )
            except OSError:
                continue
            if has_screenshots:
                return str(candidate)

    return None


def _resolve_obsidian_tool_inputs(
    *,
    minutes_file: str | None,
    notes_markdown: str | None,
    screenshots_dir: str | None,
    source_stem: str | None,
) -> tuple[str | None, str, str | None, str | None]:
    """Resolve `(error_msg, notes_body, effective_stem, effective_screenshots_dir)`."""
    has_minutes = minutes_file is not None and bool(str(minutes_file).strip())
    has_notes = notes_markdown is not None and bool(str(notes_markdown).strip())

    if not has_minutes and not has_notes:
        return "Error: provide either minutes_file or notes_markdown.", "", None, None

    explicit_stem = (source_stem or "").strip() or None
    explicit_shots = (
        str(screenshots_dir).strip()
        if screenshots_dir is not None and str(screenshots_dir).strip()
        else None
    )

    if has_minutes:
        minutes_path = _resolve_minutes_file_path(str(minutes_file))
        if not minutes_path.exists():
            return f"Error: file not found: {minutes_path}", "", None, None
        if not minutes_path.is_file():
            return f"Error: minutes_file is not a file: {minutes_path}", "", None, None
        try:
            raw_text = minutes_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return f"Error: {type(exc).__name__}: {exc}", "", None, None

        clean_body, metadata = _parse_minutes_document(raw_text)
        effective_stem = explicit_stem or _extract_minutes_source_stem(minutes_path, metadata)
        resolved_notes = str(notes_markdown) if has_notes else clean_body
        if not resolved_notes.strip():
            return "Error: no Meeting Notes content found in minutes_file.", "", None, None

        effective_shots = (
            explicit_shots
            if explicit_shots is not None
            else _resolve_minutes_screenshots_dir(
                minutes_path, resolved_notes, metadata, effective_stem
            )
        )
        return None, resolved_notes, effective_stem, effective_shots

    return None, str(notes_markdown), explicit_stem, explicit_shots


def _resolve_obsidian_vault_path(vault_path: str | None) -> str:
    """Return explicit vault_path when non-blank (or containing NUL), else configured default."""
    if vault_path is not None:
        raw = str(vault_path)
        if "\x00" in raw or raw.strip():
            return raw
    return default_obsidian_vault_path()


@mcp.tool()
def prepare_obsidian_export(
    vault_path: str | None = None,
    minutes_file: str | None = None,
    notes_markdown: str | None = None,
    screenshots_dir: str | None = None,
    source_stem: str | None = None,
    chat_history: list | str | None = None,
    attachment_prefix: str | None = None,
    output_language: str | None = None,
    export_date: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Preview an Obsidian vault export without writing any files to disk.

    Validates `vault_path` (falling back to the configured default Obsidian
    vault path when omitted or blank), extracts clean Meeting Notes from
    `minutes_file` (stripping internal metadata headers and trailing Screenshot
    alignment checks) or uses `notes_markdown`, derives the `YYYY-MM-DD <Title>`
    target folder, checks for existing folder collisions (`exists`), counts
    available Screenshot files in `screenshots_dir`, and distills optional
    `Meeting Chat` (`chat_history`) into a FAQ draft via the configured `Provider`.

    `minutes_file` may be an absolute path or a filename under
    `artifacts/meeting_minutes/`. Returns a JSON object string, or an `"Error: ..."`
    message on validation or `Provider` failure.
    """
    error_msg, resolved_notes, effective_stem, effective_shots = _resolve_obsidian_tool_inputs(
        minutes_file=minutes_file,
        notes_markdown=notes_markdown,
        screenshots_dir=screenshots_dir,
        source_stem=source_stem,
    )
    if error_msg:
        return error_msg

    resolved_vault_path = _resolve_obsidian_vault_path(vault_path)
    if not resolved_vault_path:
        return (
            "Error: ValueError: Please enter or select an Obsidian vault folder path, "
            "or configure a default vault path (obsidian_vault_path / LLM_OBSIDIAN_VAULT_PATH)."
        )

    p = _resolve_llm_params(base_url, api_key, model)
    effective_effort = (
        reasoning_effort if reasoning_effort is not None else _default_reasoning_effort()
    )

    try:
        prepared = _pipeline.prepare_obsidian_export(
            vault_path=resolved_vault_path,
            notes_markdown=resolved_notes,
            source_stem=effective_stem,
            screenshots_dir=effective_shots,
            chat_history=chat_history,
            base_url=p["base_url"],
            api_key=p["api_key"],
            model=p["model"],
            output_language=output_language,
            reasoning_effort=effective_effort,
            export_date=export_date,
            attachment_prefix=attachment_prefix,
        )
        return json.dumps(prepared, indent=2, default=str)
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


@mcp.tool()
def export_to_obsidian(
    vault_path: str | None = None,
    minutes_file: str | None = None,
    notes_markdown: str | None = None,
    screenshots_dir: str | None = None,
    source_stem: str | None = None,
    chat_history: list | str | None = None,
    faq_markdown: str | None = None,
    attachment_prefix: str | None = None,
    overwrite: bool = False,
    output_language: str | None = None,
    export_date: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Statelessly export Meeting Notes, Screenshot attachments, and optional FAQ to an Obsidian vault.

    Accepts either `minutes_file` (saved `.minutes.md` artifact, with internal
    headers and trailing Screenshot alignment checks stripped automatically) or
    explicit `notes_markdown` (plus optional `screenshots_dir`). When
    `vault_path` is omitted or blank, falls back to the configured default
    Obsidian vault path. Rewrites Screenshot links into
    `attachment/<prefix>_NN.<ext>` and copies Screenshot files non-destructively
    (omitting `attachment/` when zero Screenshots exist).

    When `faq_markdown` is provided (including `""`), it overrides `chat_history`
    and skips `Provider` FAQ distillation (`""` suppresses the FAQ file). When
    `faq_markdown` is omitted and `chat_history` is provided, the `Provider`
    distills `Meeting Chat` into `<YYYY-MM-DD Title> - FAQ.md`.

    Collision protection: when `overwrite=False` (default) and the target
    meeting folder already exists, returns a JSON conflict payload (`status="conflict"`,
    `written=False`, `exported=False`, `error=...`) without modifying any files.
    When `overwrite=True`, selectively replaces exported files while preserving
    unrelated user files.
    """
    error_msg, resolved_notes, effective_stem, effective_shots = _resolve_obsidian_tool_inputs(
        minutes_file=minutes_file,
        notes_markdown=notes_markdown,
        screenshots_dir=screenshots_dir,
        source_stem=source_stem,
    )
    if error_msg:
        return error_msg

    resolved_vault_path = _resolve_obsidian_vault_path(vault_path)
    if not resolved_vault_path:
        return (
            "Error: ValueError: Please enter or select an Obsidian vault folder path, "
            "or configure a default vault path (obsidian_vault_path / LLM_OBSIDIAN_VAULT_PATH)."
        )

    p = _resolve_llm_params(base_url, api_key, model)
    effective_effort = (
        reasoning_effort if reasoning_effort is not None else _default_reasoning_effort()
    )
    effective_chat_history = None if faq_markdown is not None else chat_history

    try:
        prepared = _pipeline.prepare_obsidian_export(
            vault_path=resolved_vault_path,
            notes_markdown=resolved_notes,
            source_stem=effective_stem,
            screenshots_dir=effective_shots,
            chat_history=effective_chat_history,
            base_url=p["base_url"],
            api_key=p["api_key"],
            model=p["model"],
            output_language=output_language,
            reasoning_effort=effective_effort,
            export_date=export_date,
            attachment_prefix=attachment_prefix,
        )
        export_kwargs: dict[str, Any] = {
            "attachment_prefix": attachment_prefix,
            "overwrite": overwrite,
        }
        if faq_markdown is not None:
            export_kwargs["faq_markdown"] = faq_markdown

        result = _pipeline.export_to_obsidian(prepared, **export_kwargs)
        return json.dumps(result, indent=2, default=str)
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


# ===================================================================
# RESOURCES
# ===================================================================


@mcp.resource("meeting-notes://minutes/latest")
def resource_latest_minutes() -> str:
    """The most recently generated meeting-minutes markdown content."""
    latest = _latest_minutes_path()
    if latest is None:
        return "No meeting minutes found yet."
    return latest.read_text(encoding="utf-8")


@mcp.resource("meeting-notes://minutes/list")
def resource_minutes_list() -> str:
    """JSON list of all saved meeting-minutes files."""
    return list_meeting_minutes()


@mcp.resource("meeting-notes://config/status")
def resource_config_status() -> str:
    """Current configuration status showing loaded .env defaults."""
    defaults = ProxyDefaults.from_env()
    return defaults.status_markdown()


# ===================================================================
# Entry point
# ===================================================================


def main(argv: list[str] | None = None) -> None:
    """Run the Meeting Notes Helper MCP server."""
    parser = argparse.ArgumentParser(
        prog="meeting-notes-mcp",
        description="Run the Meeting Notes Helper MCP server.",
    )
    parser.add_argument(
        "--sse",
        action="store_true",
        help="Use SSE transport on http://localhost:8000/sse instead of stdio.",
    )
    args = parser.parse_args(argv)
    transport = "sse" if args.sse else "stdio"
    mcp.run(transport=transport)


if __name__ == "__main__":
    main()
