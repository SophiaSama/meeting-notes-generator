"""FastAPI web backend and SSE streaming server for Meeting Notes Helper."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import uuid

import gradio as gr
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
import uvicorn

from .bootstrap import ProxyDefaults, mask_secret, setup_runtime_environment
from .llm import REASONING_EFFORT_CHOICES, LLMService
from .notes import NotesService, extract_notes_preview_html, retheme_exported_html
from .pipeline import MeetingContext, PipelineService
from .themes import DEFAULT_THEME, get_theme, theme_catalog
from .video import VideoService
from .views import (
    STARTER_QUESTIONS,
    classify_error,
    format_elapsed_time,
    format_obsidian_export_success,
    format_obsidian_overwrite_warning,
    format_obsidian_prepare_status,
    map_progress_to_stage,
)

setup_runtime_environment()

STATIC_DIR = Path(__file__).resolve().parent / "static"

LANGUAGES: list[str] = [
    "English",
    "Spanish",
    "French",
    "German",
    "Japanese",
    "Chinese",
    "Portuguese",
    "Korean",
]

TRANSCRIPT_EXTENSIONS = {".txt", ".md", ".rtf"}
_SAFE_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{4,80}$")
MAX_SESSIONS = 32


@dataclass
class JobState:
    """Thread-safe progress and result stream state for one generation run."""

    job_id: str
    transcript_only: bool
    started_at: float = field(default_factory=time.monotonic)
    cond: threading.Condition = field(default_factory=threading.Condition)
    events_log: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False

    def emit(self, event: str, data: dict[str, Any]) -> None:
        with self.cond:
            self.events_log.append({"event": event, "data": data})
            if event in ("complete", "error"):
                self.done = True
            self.cond.notify_all()

    def wait_for_events(self, cursor: int, timeout: float = 15.0) -> tuple[list[dict[str, Any]], int, bool]:
        with self.cond:
            if cursor < len(self.events_log):
                items = list(self.events_log[cursor:])
                return items, len(self.events_log), self.done
            if self.done:
                return [], cursor, True
            self.cond.wait(timeout=timeout)
            items = list(self.events_log[cursor:])
            return items, len(self.events_log), self.done


_TK_FOLDER_PICKER_SCRIPT = (
    "import sys, tkinter as tk\n"
    "from tkinter import filedialog\n"
    "root = tk.Tk()\n"
    "root.withdraw()\n"
    "try:\n"
    "    root.attributes('-topmost', True)\n"
    "except Exception:\n"
    "    pass\n"
    "init_dir = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None\n"
    "chosen = filedialog.askdirectory(title='Select Obsidian Vault folder', initialdir=init_dir)\n"
    "root.destroy()\n"
    "if not chosen:\n"
    "    sys.stderr.write('User canceled\\n')\n"
    "    sys.exit(1)\n"
    "print(chosen)\n"
)

_MACOS_FOLDER_PICKER_SCRIPT = (
    'use framework "AppKit"\n'
    'use framework "Foundation"\n'
    "on run argv\n"
    "  set appInst to current application's NSApplication's |sharedApplication|()\n"
    "  appInst's |setActivationPolicy|:(current application's NSApplicationActivationPolicyAccessory)\n"
    "  set panel to current application's NSOpenPanel's |openPanel|()\n"
    '  panel\'s |setTitle|:"Select Obsidian Vault folder"\n'
    '  panel\'s |setMessage|:"Select Obsidian Vault folder"\n'
    '  panel\'s |setPrompt|:"Select"\n'
    "  panel's |setCanChooseFiles|:false\n"
    "  panel's |setCanChooseDirectories|:true\n"
    "  panel's |setCanCreateDirectories|:true\n"
    "  panel's |setAllowsMultipleSelection|:false\n"
    "  set behavior to ((current application's NSWindowCollectionBehaviorCanJoinAllSpaces) as integer)"
    " + ((current application's NSWindowCollectionBehaviorFullScreenAuxiliary) as integer)\n"
    "  panel's |setCollectionBehavior|:behavior\n"
    "  panel's |setFloatingPanel|:true\n"
    "  panel's |setLevel|:(current application's NSModalPanelWindowLevel)\n"
    '  if (count of argv) > 0 and item 1 of argv is not "" then\n'
    "    set dirURL to current application's NSURL's |fileURLWithPath|:(item 1 of argv)\n"
    "    panel's |setDirectoryURL|:dirURL\n"
    "  end if\n"
    '  if (count of argv) > 1 and item 2 of argv is "--dry-run" then\n'
    "    set probeURL to panel's |URL|()\n"
    "    set checkURL to panel's |directoryURL|()\n"
    "    return ((checkURL's |path|()) as text)\n"
    "  end if\n"
    "  appInst's |activateIgnoringOtherApps|:true\n"
    "  panel's |makeKeyAndOrderFront|:(missing value)\n"
    "  set resp to panel's |runModal|()\n"
    "  if (resp as integer) is 1 then\n"
    "    set pickedURL to panel's |URL|()\n"
    "    if pickedURL is missing value then\n"
    "      error number -128\n"
    "    end if\n"
    "    return ((pickedURL's |path|()) as text)\n"
    "  else\n"
    "    error number -128\n"
    "  end if\n"
    "end run\n"
)

_WINDOWS_FOLDER_PICKER_SCRIPT = (
    "Add-Type -AssemblyName System.Windows.Forms; "
    "$dlg = New-Object System.Windows.Forms.FolderBrowserDialog; "
    "$dlg.Description = 'Select Obsidian Vault folder'; "
    "$dlg.ShowNewFolderButton = $true; "
    "if ($env:MEETING_NOTES_PICKER_INIT_DIR -and "
    "(Test-Path -LiteralPath $env:MEETING_NOTES_PICKER_INIT_DIR -PathType Container)) { "
    "$dlg.SelectedPath = $env:MEETING_NOTES_PICKER_INIT_DIR }; "
    "if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { "
    "Write-Output $dlg.SelectedPath } else { "
    "[Console]::Error.WriteLine('User canceled'); exit 1 }"
)


def _normalize_picked_directory(raw_stdout: str) -> str:
    """Trim picker stdout and remove trailing path separators except filesystem roots."""
    picked = (raw_stdout or "").strip()
    if not picked:
        return ""
    if len(picked) > 1 and picked.endswith(("/", "\\")):
        if not (len(picked) == 3 and picked[1] == ":" and picked[2] in ("/", "\\")):
            picked = picked.rstrip("/\\") or picked[0]
    return picked


def _build_folder_picker_command(
    current_vault_path: str = "",
) -> tuple[list[str], dict[str, str] | None]:
    """Build a cross-platform short-lived subprocess command for selecting a folder."""
    initial_dir = ""
    candidate = (str(current_vault_path) if current_vault_path is not None else "").strip()
    if candidate:
        try:
            expanded = Path(candidate).expanduser()
            if expanded.is_dir():
                initial_dir = str(expanded)
        except (OSError, ValueError, RuntimeError):
            initial_dir = ""

    if sys.platform == "darwin":
        cmd = ["osascript", "-e", _MACOS_FOLDER_PICKER_SCRIPT]
        if initial_dir:
            cmd.append(initial_dir)
        return cmd, None

    if sys.platform.startswith("win"):
        powershell_exe = (
            shutil.which("powershell")
            or shutil.which("pwsh")
            or "powershell"
        )
        cmd = [
            powershell_exe,
            "-NoProfile",
            "-NonInteractive",
            "-STA",
            "-Command",
            _WINDOWS_FOLDER_PICKER_SCRIPT,
        ]
        env = os.environ.copy()
        if initial_dir:
            env["MEETING_NOTES_PICKER_INIT_DIR"] = initial_dir
        return cmd, env

    zenity = shutil.which("zenity")
    if zenity:
        cmd = [
            zenity,
            "--file-selection",
            "--directory",
            "--title=Select Obsidian Vault folder",
        ]
        if initial_dir:
            cmd.append(f"--filename={initial_dir.rstrip('/')}/")
        return cmd, None

    kdialog = shutil.which("kdialog")
    if kdialog:
        start_dir = initial_dir
        if not start_dir:
            try:
                start_dir = str(Path.home())
            except (OSError, RuntimeError):
                start_dir = ""
        cmd = [kdialog, "--getexistingdirectory"]
        if start_dir:
            cmd.append(start_dir)
        cmd.extend(["--title", "Select Obsidian Vault folder"])
        return cmd, None

    cmd = [sys.executable, "-c", _TK_FOLDER_PICKER_SCRIPT]
    if initial_dir:
        cmd.append(initial_dir)
    return cmd, None


def pick_obsidian_folder(current_vault_path: str = "") -> dict[str, Any]:
    """Open a native OS folder picker in a short-lived subprocess with manual fallback."""
    try:
        cmd, env = _build_folder_picker_command(current_vault_path)
        run_kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 60,
        }
        if env is not None:
            run_kwargs["env"] = env
        result = subprocess.run(cmd, **run_kwargs)
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "path": "",
            "message": "Folder picker timed out. Enter or paste the Obsidian Vault Path manually.",
        }
    except Exception:
        return {
            "status": "unavailable",
            "path": "",
            "message": "Native folder picker unavailable in this environment. Enter or paste the Obsidian Vault Path manually.",
        }

    returncode = getattr(result, "returncode", 1)
    if returncode == 0:
        picked = _normalize_picked_directory(getattr(result, "stdout", "") or "")
        if picked:
            return {
                "status": "selected",
                "path": picked,
                "message": f"Selected Obsidian Vault Path: `{picked}`",
            }
        return {
            "status": "empty",
            "path": "",
            "message": "No folder selected. Enter or paste the Obsidian Vault Path manually.",
        }

    stderr_lower = (getattr(result, "stderr", "") or "").strip().lower()
    is_user_cancel = (
        "cancel" in stderr_lower
        or "-128" in stderr_lower
        or (not stderr_lower and returncode == 1)
    )
    if is_user_cancel:
        return {
            "status": "canceled",
            "path": "",
            "message": "Folder selection canceled. Existing Obsidian Vault Path kept.",
        }

    return {
        "status": "unavailable",
        "path": "",
        "message": "Native folder picker unavailable in this environment. Enter or paste the Obsidian Vault Path manually.",
    }


def _compute_effective_source_signature(
    *,
    video_file: Any = None,
    transcript_file: Any = None,
) -> str:
    """Compute source signature, falling back to normalized path when mock files are absent on disk."""
    sig = PipelineService.compute_source_signature(
        video_file=video_file,
        transcript_file=transcript_file,
    )
    if sig:
        return sig
    if video_file is not None and not (isinstance(video_file, str) and not video_file.strip()):
        video_path = PipelineService._resolve_optional_file_path(
            video_file, keys=("path", "video", "name")
        )
        return f"path:video:{video_path or str(video_file).strip()}"
    if transcript_file is not None and not (
        isinstance(transcript_file, str) and not transcript_file.strip()
    ):
        tx_path = PipelineService._resolve_optional_file_path(
            transcript_file, keys=("path", "name")
        )
        return f"path:transcript:{tx_path or str(transcript_file).strip()}"
    return ""


def _find_version_by_id(
    versions: list[dict[str, Any]] | None,
    generation_id: str | None,
) -> dict[str, Any] | None:
    if not generation_id or not versions:
        return None
    for entry in versions:
        if isinstance(entry, dict) and entry.get("generation_id") == generation_id:
            return entry
    return None


def _serialize_version_list(versions: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for v in versions or []:
        if not isinstance(v, dict) or not v.get("generation_id"):
            continue
        serialized.append({
            "generation_id": str(v["generation_id"]),
            "version_number": int(v.get("version_number") or 1),
            "version_label": str(v.get("version_label") or v["generation_id"]),
            "notes_style": str(v.get("notes_style") or ""),
            "output_language": str(v.get("output_language") or ""),
            "model": str(v.get("model") or ""),
            "created_at": str(v.get("created_at") or ""),
        })
    return serialized


def _has_exportable_notes(meeting_context: Any) -> bool:
    """Return True iff meeting_context is valid and contains non-empty Meeting Notes."""
    if not isinstance(meeting_context, dict):
        return False
    if not PipelineService._is_valid_meeting_context(meeting_context):
        return False
    return bool(
        str(meeting_context.get("raw_notes") or "").strip()
        or str(meeting_context.get("markdown_notes") or "").strip()
    )


@dataclass
class SessionState:
    """Isolated per-browser-tab state for uploads, generated notes, and Q&A."""

    session_id: str
    temp_dir: Path
    recording_path: Path | None = None
    recording_name: str | None = None
    recording_size: int = 0
    transcript_path: Path | None = None
    transcript_name: str | None = None
    transcript_size: int = 0
    meeting_context: Any = None
    notes_versions: list[dict[str, Any]] = field(default_factory=list)
    active_generation_id: str | None = None
    chat_histories: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    qa_budget_statuses: dict[str, str] = field(default_factory=dict)
    chat_attachments: dict[str, dict[str, Any]] = field(default_factory=dict)
    obsidian_pending_export: dict[str, Any] | None = None
    chat_history: list[dict[str, Any]] = field(default_factory=list)
    notes_markdown: str = ""
    preview_html: str = ""
    export_html: str = ""
    export_filename: str = "meeting_notes.html"
    screenshots: list[dict[str, Any]] = field(default_factory=list)
    jobs: dict[str, JobState] = field(default_factory=dict)
    active_job_id: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


class TestConnectionRequest(BaseModel):
    base_url: str = ""
    api_key: str | None = None
    model: str = ""
    reasoning_effort: str | None = None


class GenerateRequest(BaseModel):
    base_url: str = ""
    api_key: str | None = None
    model: str = ""
    reasoning_effort: str | None = None
    interval_seconds: int = 30
    max_frames: int = 8
    notes_style: str = "Executive Summary"
    output_language: str = "English"


class ChatRequest(BaseModel):
    question: str = ""
    base_url: str = ""
    api_key: str | None = None
    model: str = ""
    reasoning_effort: str | None = None
    output_language: str | None = "English"
    generation_id: str | None = None
    attachment_ids: list[str] = Field(default_factory=list)
    attachments: list[str] = Field(default_factory=list)


class SelectVersionRequest(BaseModel):
    generation_id: str


class ObsidianBrowseRequest(BaseModel):
    vault_path: str = ""


class ObsidianPrepareRequest(BaseModel):
    vault_path: str = ""
    attachment_prefix: str = "screenshot"
    base_url: str = ""
    api_key: str | None = None
    model: str = ""
    reasoning_effort: str | None = None
    output_language: str | None = "English"


class ObsidianExportRequest(BaseModel):
    attachment_prefix: str = "screenshot"
    faq_markdown: str = ""


def _serialize_chat_history(
    session: SessionState,
    history: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Serialize internal PipelineService chat history (with image paths) for JSON responses."""
    path_to_meta: dict[str, dict[str, Any]] = {}
    for att_id, meta in (session.chat_attachments or {}).items():
        path_obj = meta.get("path")
        if path_obj is not None:
            path_to_meta[str(path_obj)] = {"id": att_id, **meta}
            try:
                path_to_meta[str(Path(path_obj).resolve())] = {"id": att_id, **meta}
            except OSError:
                pass

    serialized: list[dict[str, Any]] = []
    for entry in history or []:
        if not isinstance(entry, dict):
            continue
        role = str(entry.get("role") or "user")
        content = entry.get("content")
        if isinstance(content, str):
            serialized.append({"role": role, "content": content, "attachments": []})
            continue
        if isinstance(content, list):
            text_parts: list[str] = []
            imgs: list[dict[str, str]] = []
            for part in content:
                if isinstance(part, str):
                    if part.strip():
                        text_parts.append(part.strip())
                elif isinstance(part, dict):
                    raw_path = part.get("path")
                    if raw_path:
                        p_str = str(raw_path)
                        meta = path_to_meta.get(p_str)
                        if meta is None:
                            try:
                                meta = path_to_meta.get(str(Path(p_str).resolve()))
                            except OSError:
                                meta = None
                        if meta:
                            imgs.append({
                                "id": str(meta["id"]),
                                "filename": str(meta.get("filename") or Path(p_str).name),
                                "url": f"/api/sessions/{session.session_id}/chat-attachments/{meta['id']}",
                            })
                        else:
                            imgs.append({
                                "id": "",
                                "filename": Path(p_str).name,
                                "url": "",
                            })
                    elif part.get("text"):
                        text_parts.append(str(part["text"]).strip())
            serialized.append({
                "role": role,
                "content": "\n".join(text_parts),
                "attachments": imgs,
            })
            continue
        serialized.append({
            "role": role,
            "content": PipelineService._extract_chat_message_text(content),
            "attachments": [],
        })
    return serialized


def _validate_session_id(session_id: str) -> str:
    if not _SAFE_SESSION_RE.match(session_id):
        raise HTTPException(status_code=400, detail="Invalid session id.")
    return session_id


def _sanitize_filename(filename: str | None, fallback: str) -> str:
    candidate = Path(filename or fallback).name.strip()
    candidate = re.sub(r"[\x00-\x1f/\\]+", "_", candidate)
    return candidate or fallback


def _image_bytes_from_pil(img: Image.Image) -> tuple[bytes, str]:
    buf = io.BytesIO()
    rgb = img.convert("RGB") if img.mode not in ("RGB", "L") else img
    rgb.save(buf, format="JPEG", quality=84)
    return buf.getvalue(), "image/jpeg"


def _serialize_thumbnails(thumbnails: Any, meeting_context: Any) -> list[dict[str, Any]]:
    """Normalize pipeline thumbnail outputs (PIL Images, (src, caption) pairs, or paths)."""
    if not thumbnails:
        return []

    ctx_frames: list[dict[str, Any]] = []
    if isinstance(meeting_context, dict):
        raw_frames = meeting_context.get("frames")
        if isinstance(raw_frames, list):
            ctx_frames = [f for f in raw_frames if isinstance(f, dict)]

    serialized: list[dict[str, Any]] = []
    for idx, item in enumerate(thumbnails):
        caption = ""
        source = item
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            source = item[0]
            caption = str(item[1] or "").strip()

        raw_bytes: bytes | None = None
        media_type = "image/jpeg"

        if isinstance(source, Image.Image):
            raw_bytes, media_type = _image_bytes_from_pil(source)
        elif isinstance(source, (str, Path)):
            p = Path(source)
            if p.exists() and p.is_file():
                raw_bytes = p.read_bytes()
                media_type = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"

        if raw_bytes is None:
            continue

        if not caption:
            if idx < len(ctx_frames):
                time_str = str(ctx_frames[idx].get("time_str") or "").strip()
                caption = f"Screenshot {idx + 1} ({time_str})" if time_str else f"Screenshot {idx + 1}"
            else:
                caption = f"Screenshot {idx + 1}"

        serialized.append({
            "index": len(serialized),
            "caption": caption,
            "bytes": raw_bytes,
            "media_type": media_type,
        })
    return serialized


def _build_duplicate_notice(pipeline_service: PipelineService, video_path: Path) -> dict[str, Any]:
    """Query duplicate upload index without emitting Gradio UI side effects."""
    empty = {"detected": False, "message": "", "first_seen": "", "minutes_name": None}
    lookup = getattr(pipeline_service, "lookup_duplicate", None)
    if not callable(lookup):
        return empty
    try:
        dup = lookup(video_path)
    except Exception:
        return empty
    if not dup:
        return empty

    first_seen = str(dup.get("first_seen", "") or "")
    when = f" on {first_seen}" if first_seen else ""
    minutes_name = dup.get("minutes_name")
    minutes_hint = (
        f" Existing notes: artifacts/meeting_minutes/{minutes_name}."
        if minutes_name
        else ""
    )
    message = (
        f"This Recording was already uploaded{when}, so it will reuse the existing staged copy.{minutes_hint} "
        "You can still generate Meeting Notes from it."
    )
    return {
        "detected": True,
        "message": message,
        "first_seen": first_seen,
        "minutes_name": minutes_name,
    }


def _compute_capture_recommendation(
    video_service: VideoService,
    pipeline_service: PipelineService,
    video_path: Path,
) -> dict[str, Any] | None:
    """Compute recommended capture interval & max screenshots for an uploaded Recording."""
    try:
        info = video_service.get_video_info(str(video_path))
        duration = float(info.get("duration") or 0.0)
    except Exception:
        return None
    if duration <= 0:
        return None

    avg_frame_request_bytes: int | None = None
    try:
        sample_count = 3
        sample_interval = max(10, int(duration / (sample_count + 1)))
        frames = video_service.extract_frames(
            str(video_path),
            interval_seconds=sample_interval,
            max_frames=sample_count,
        )
        sizes = [len(frame.get("base64_jpeg", "").encode("utf-8")) + 256 for frame in frames]
        if sizes:
            avg_frame_request_bytes = max(1, round(sum(sizes) / len(sizes)))
    except Exception:
        avg_frame_request_bytes = None

    rec = pipeline_service.recommend_capture_settings(
        duration_seconds=duration,
        resolution=info.get("resolution", ""),
        avg_frame_request_bytes=avg_frame_request_bytes,
    )
    return {
        "interval_seconds": int(rec["interval_seconds"]),
        "max_frames": int(rec["max_frames"]),
        "estimated_mb": round(rec["estimated_request_bytes"] / 1_048_576, 1),
        "budget_mb": round(rec["budget_bytes"] / 1_048_576, 1),
        "duration_str": video_service.format_duration(duration),
        "basis": "sampled screenshots" if avg_frame_request_bytes else "duration and resolution",
    }


def create_web_app(
    *,
    llm_service: LLMService | None = None,
    video_service: VideoService | None = None,
    notes_service: NotesService | None = None,
    pipeline_service: PipelineService | None = None,
    defaults: ProxyDefaults | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application wrapping Meeting Notes Helper services."""
    resolved_defaults = defaults or ProxyDefaults.from_env()
    if pipeline_service is not None:
        resolved_pipeline = pipeline_service
        resolved_llm = llm_service or pipeline_service.llm_service
        resolved_video = video_service or pipeline_service.video_service
        resolved_notes = notes_service or pipeline_service.notes_service
    else:
        resolved_llm = llm_service or LLMService()
        resolved_video = video_service or VideoService(resolved_llm)
        resolved_notes = notes_service or NotesService()
        resolved_pipeline = PipelineService(
            resolved_llm,
            resolved_video,
            resolved_notes,
        )

    sessions: OrderedDict[str, SessionState] = OrderedDict()
    sessions_lock = threading.Lock()

    def _evict_idle_session_locked() -> None:
        for sid, candidate in list(sessions.items()):
            active = candidate.jobs.get(candidate.active_job_id) if candidate.active_job_id else None
            if active is None or active.done:
                sessions.pop(sid, None)
                shutil.rmtree(candidate.temp_dir, ignore_errors=True)
                return

    def get_session(session_id: str) -> SessionState:
        clean_id = _validate_session_id(session_id)
        with sessions_lock:
            state = sessions.get(clean_id)
            if state is not None:
                sessions.move_to_end(clean_id)
                return state
            if len(sessions) >= MAX_SESSIONS:
                _evict_idle_session_locked()
            temp_dir = Path(tempfile.mkdtemp(prefix="meeting_notes_session_"))
            state = SessionState(session_id=clean_id, temp_dir=temp_dir)
            sessions[clean_id] = state
            return state

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="Meeting Notes Helper")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def add_static_no_cache_header(request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.post("/api/sessions")
    async def create_session() -> JSONResponse:
        sid = uuid.uuid4().hex
        get_session(sid)
        return JSONResponse({"session_id": sid})

    @app.get("/")
    async def serve_index() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            media_type="text/html",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/config")
    async def get_config() -> JSONResponse:
        configured = bool((resolved_defaults.api_key or "").strip())
        status_lines = [
            line.strip()
            for line in resolved_defaults.status_markdown().splitlines()
            if line.strip()
        ]
        return JSONResponse({
            "provider": {
                "base_url": resolved_defaults.base_url,
                "model": resolved_defaults.model,
                "reasoning_effort": resolved_defaults.reasoning_effort,
                "api_key_configured": configured,
                "api_key_masked": mask_secret(resolved_defaults.api_key),
                "status_lines": status_lines,
            },
            "notes_styles": list(resolved_notes.STYLE_GUIDES.keys()),
            "languages": LANGUAGES,
            "reasoning_effort_choices": list(REASONING_EFFORT_CHOICES),
            "starter_questions": list(STARTER_QUESTIONS),
            "themes": theme_catalog(),
            "default_theme": DEFAULT_THEME,
        })

    @app.post("/api/test-connection")
    async def test_connection(payload: TestConnectionRequest) -> JSONResponse:
        effective_key = (payload.api_key or "").strip() or resolved_defaults.api_key
        base_url = (payload.base_url or "").strip() or resolved_defaults.base_url
        model = (payload.model or "").strip() or resolved_defaults.model
        effort = payload.reasoning_effort or resolved_defaults.reasoning_effort

        result = await asyncio.to_thread(
            resolved_llm.test_connection,
            base_url=base_url,
            api_key=effective_key,
            model=model,
            reasoning_effort=effort,
        )
        ok = isinstance(result, str) and result.startswith("✅")
        return JSONResponse({
            "ok": ok,
            "message": result,
            "model": model if ok else "",
        })

    @app.post("/api/sessions/{session_id}/upload")
    async def upload_file(
        session_id: str,
        file: UploadFile = File(...),
        kind: str = Form("auto"),
    ) -> JSONResponse:
        session = get_session(session_id)
        safe_name = _sanitize_filename(file.filename, "upload.bin")
        ext = Path(safe_name).suffix.lower()

        resolved_kind = kind.strip().lower()
        if resolved_kind not in ("recording", "transcript", "auto"):
            raise HTTPException(status_code=400, detail="Unsupported upload kind.")
        if resolved_kind == "auto":
            resolved_kind = "transcript" if ext in TRANSCRIPT_EXTENSIONS else "recording"

        subdir = session.temp_dir / resolved_kind
        subdir.mkdir(parents=True, exist_ok=True)
        dest_path = subdir / safe_name

        total_bytes = 0
        with dest_path.open("wb") as out_fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                out_fh.write(chunk)
        await file.close()

        duplicate: dict[str, Any] = {
            "detected": False,
            "message": "",
            "first_seen": "",
            "minutes_name": None,
        }
        recommendation: dict[str, Any] | None = None

        with session.lock:
            if resolved_kind == "recording":
                if session.recording_path and session.recording_path != dest_path and session.recording_path.exists():
                    session.recording_path.unlink(missing_ok=True)
                session.recording_path = dest_path
                session.recording_name = safe_name
                session.recording_size = total_bytes
                # Strict single-source mutual exclusion: clear any staged Transcript.
                if session.transcript_path and session.transcript_path.exists():
                    session.transcript_path.unlink(missing_ok=True)
                session.transcript_path = None
                session.transcript_name = None
                session.transcript_size = 0
            else:
                if session.transcript_path and session.transcript_path != dest_path and session.transcript_path.exists():
                    session.transcript_path.unlink(missing_ok=True)
                session.transcript_path = dest_path
                session.transcript_name = safe_name
                session.transcript_size = total_bytes
                # Strict single-source mutual exclusion: clear any staged Recording.
                if session.recording_path and session.recording_path.exists():
                    session.recording_path.unlink(missing_ok=True)
                session.recording_path = None
                session.recording_name = None
                session.recording_size = 0
            has_recording = session.recording_path is not None
            has_transcript = session.transcript_path is not None

        if resolved_kind == "recording":
            duplicate = await asyncio.to_thread(_build_duplicate_notice, resolved_pipeline, dest_path)
            recommendation = await asyncio.to_thread(
                _compute_capture_recommendation,
                resolved_video,
                resolved_pipeline,
                dest_path,
            )

        return JSONResponse({
            "kind": resolved_kind,
            "filename": safe_name,
            "size_bytes": total_bytes,
            "duplicate": duplicate,
            "recommendation": recommendation,
            "has_recording": has_recording,
            "has_transcript": has_transcript,
            "transcript_only": has_transcript and not has_recording,
        })

    @app.delete("/api/sessions/{session_id}/upload/{kind}")
    async def delete_upload(session_id: str, kind: str) -> JSONResponse:
        session = get_session(session_id)
        clean_kind = kind.strip().lower()
        if clean_kind not in ("recording", "transcript"):
            raise HTTPException(status_code=400, detail="Invalid upload kind.")

        with session.lock:
            if clean_kind == "recording":
                if session.recording_path and session.recording_path.exists():
                    session.recording_path.unlink(missing_ok=True)
                session.recording_path = None
                session.recording_name = None
                session.recording_size = 0
            else:
                if session.transcript_path and session.transcript_path.exists():
                    session.transcript_path.unlink(missing_ok=True)
                session.transcript_path = None
                session.transcript_name = None
                session.transcript_size = 0
            has_recording = session.recording_path is not None
            has_transcript = session.transcript_path is not None

        return JSONResponse({
            "has_recording": has_recording,
            "has_transcript": has_transcript,
            "transcript_only": has_transcript and not has_recording,
        })

    @app.post("/api/sessions/{session_id}/generate", status_code=202)
    async def generate_notes(session_id: str, payload: GenerateRequest) -> JSONResponse:
        session = get_session(session_id)

        with session.lock:
            if session.active_job_id is not None:
                active = session.jobs.get(session.active_job_id)
                if active is not None and not active.done:
                    raise HTTPException(status_code=409, detail="Generation is already in progress.")

            video_arg = str(session.recording_path) if session.recording_path else None
            transcript_arg = str(session.transcript_path) if session.transcript_path else None
            transcript_only = bool(transcript_arg and not video_arg)
            prior_versions = [
                dict(v) for v in session.notes_versions if isinstance(v, dict)
            ]
            prior_histories = {
                k: list(val)
                for k, val in session.chat_histories.items()
                if isinstance(val, list)
            }
            prior_statuses = {
                k: str(val) for k, val in session.qa_budget_statuses.items()
            }
            prior_active_id = session.active_generation_id
            candidate_sig = _compute_effective_source_signature(
                video_file=video_arg,
                transcript_file=transcript_arg,
            )
            existing_sig = (
                str(prior_versions[-1].get("source_signature") or "").strip()
                if prior_versions
                else ""
            )
            job_id = f"job-{len(session.jobs) + 1}-{int(time.time() * 1000)}"
            job = JobState(job_id=job_id, transcript_only=transcript_only)
            session.jobs[job_id] = job
            session.active_job_id = job_id

        initial_stage = "Summarizing" if transcript_only else "Extracting Screenshots"
        job.emit("progress", {
            "stage": initial_stage,
            "elapsed_seconds": 0.0,
            "elapsed_text": format_elapsed_time(0.0),
            "transcript_only": transcript_only,
            "fraction": 0.0,
        })

        effective_key = (payload.api_key or "").strip() or resolved_defaults.api_key
        base_url = (payload.base_url or "").strip() or resolved_defaults.base_url
        model = (payload.model or "").strip() or resolved_defaults.model
        effort = payload.reasoning_effort or resolved_defaults.reasoning_effort

        def _worker() -> None:
            def _on_progress(fraction: float | None = None, desc: str | None = None, **kwargs: Any) -> None:
                raw_desc = desc if desc is not None else kwargs.get("desc", "")
                frac = 0.0 if fraction is None else float(fraction)
                stage = map_progress_to_stage(frac, raw_desc or "", is_transcript_only=transcript_only)
                elapsed = max(0.0, time.monotonic() - job.started_at)
                job.emit("progress", {
                    "stage": stage,
                    "elapsed_seconds": elapsed,
                    "elapsed_text": format_elapsed_time(elapsed),
                    "transcript_only": transcript_only,
                    "fraction": frac,
                })

            error_msg: str | None = None
            thumbnails: Any = []
            notes_text = ""
            html_notes = ""
            out_path: str | None = None
            meeting_context: Any = None

            try:
                result = resolved_pipeline.run_pipeline_safe(
                    video_arg,
                    base_url,
                    effective_key,
                    model,
                    payload.interval_seconds,
                    payload.max_frames,
                    payload.notes_style,
                    payload.output_language,
                    transcript_file=transcript_arg,
                    reasoning_effort=effort,
                    progress=_on_progress,
                    return_context=True,
                )
                thumbnails, notes_text, html_notes, out_path, meeting_context = result
                if not resolved_pipeline._is_valid_meeting_context(meeting_context):
                    meeting_context = None
                    error_msg = notes_text or "Generation failed without returning valid meeting context."
            except (gr.Error, Exception) as exc:
                meeting_context = None
                error_msg = str(exc)

            if error_msg or meeting_context is None:
                cause, fix = classify_error(error_msg or "")
                is_same_source_failure = bool(
                    prior_versions
                    and candidate_sig
                    and existing_sig
                    and candidate_sig == existing_sig
                )
                if is_same_source_failure:
                    active_ctx = (
                        _find_version_by_id(prior_versions, prior_active_id)
                        or prior_versions[-1]
                    )
                    resolved_active_id = str(active_ctx.get("generation_id") or "")
                    active_history = list(prior_histories.get(resolved_active_id, []))
                    active_status = prior_statuses.get(resolved_active_id) or (
                        PipelineService.format_qa_budget_status(
                            None,
                            version_label=str(active_ctx.get("version_label") or ""),
                        )
                    )
                    with session.lock:
                        session.meeting_context = active_ctx
                        session.active_generation_id = resolved_active_id or None
                        session.chat_history = active_history
                        serialized_history = _serialize_chat_history(session, active_history)
                        if session.active_job_id == job_id:
                            session.active_job_id = None
                    job.emit("error", {
                        "cause": cause,
                        "fix": fix,
                        "raw": error_msg or "",
                        "preserve_results": True,
                        "active_generation_id": resolved_active_id or None,
                        "versions": _serialize_version_list(prior_versions),
                        "chat_history": serialized_history,
                        "budget_status": active_status,
                    })
                    return

                with session.lock:
                    session.meeting_context = None
                    session.notes_versions = []
                    session.active_generation_id = None
                    session.chat_histories = {}
                    session.qa_budget_statuses = {}
                    session.obsidian_pending_export = None
                    session.chat_history = []
                    session.notes_markdown = ""
                    session.preview_html = ""
                    session.export_html = ""
                    session.screenshots = []
                    if session.active_job_id == job_id:
                        session.active_job_id = None
                job.emit("error", {
                    "cause": cause,
                    "fix": fix,
                    "raw": error_msg or "",
                    "preserve_results": False,
                })
                return

            ctx = MeetingContext(meeting_context)
            effective_sig = str(ctx.get("source_signature") or "").strip() or candidate_sig
            is_same_source_success = bool(
                prior_versions
                and effective_sig
                and existing_sig
                and effective_sig == existing_sig
            )

            ctx["generation_id"] = (
                str(ctx.get("generation_id") or "").strip() or str(uuid.uuid4())
            )
            ctx["created_at"] = (
                str(ctx.get("created_at") or "").strip()
                or datetime.now().strftime("%H:%M:%S")
            )
            if ctx.get("model") is None:
                ctx["model"] = str(model or "").strip()
            else:
                ctx["model"] = str(ctx.get("model") or "").strip()
            ctx["notes_style"] = str(
                ctx.get("notes_style") or payload.notes_style or "Executive Summary"
            )
            ctx["output_language"] = str(
                ctx.get("output_language") or payload.output_language or "English"
            )
            ctx["source_signature"] = effective_sig

            if is_same_source_success:
                next_ver = (
                    max(int(v.get("version_number", 0) or 0) for v in prior_versions) + 1
                )
                versions = list(prior_versions)
                histories = dict(prior_histories)
                statuses = dict(prior_statuses)
            else:
                next_ver = 1
                versions = []
                histories = {}
                statuses = {}

            existing_label = str(ctx.get("version_label") or "").strip()
            if existing_label and int(ctx.get("version_number") or 1) == next_ver:
                version_label = existing_label
            else:
                version_label = (
                    f"v{next_ver} · {ctx['notes_style']} · {ctx['output_language']} · "
                    f"{ctx['model'] or 'default'} · {ctx['created_at']}"
                )
            ctx["version_number"] = next_ver
            ctx["version_label"] = version_label

            versions.append(ctx)
            max_versions = max(1, int(PipelineService.max_note_versions()))
            while len(versions) > max_versions:
                evicted = versions.pop(0)
                evicted_id = evicted.get("generation_id")
                if evicted_id:
                    histories.pop(evicted_id, None)
                    statuses.pop(evicted_id, None)

            new_id = str(ctx["generation_id"])
            histories[new_id] = []
            ready_status = PipelineService.format_qa_budget_status(
                None,
                version_label=version_label,
            )
            statuses[new_id] = ready_status

            preview_html = extract_notes_preview_html(html_notes)
            screenshots = _serialize_thumbnails(thumbnails, meeting_context)
            export_filename = Path(out_path).name if out_path else "meeting_notes.html"

            with session.lock:
                session.meeting_context = ctx
                session.notes_versions = versions
                session.active_generation_id = new_id
                session.chat_histories = histories
                session.qa_budget_statuses = statuses
                session.obsidian_pending_export = None
                session.chat_history = []
                session.notes_markdown = notes_text
                session.preview_html = preview_html
                session.export_html = html_notes
                session.export_filename = export_filename
                session.screenshots = screenshots
                if session.active_job_id == job_id:
                    session.active_job_id = None

            elapsed = max(0.0, time.monotonic() - job.started_at)
            job.emit("progress", {
                "stage": "Done",
                "elapsed_seconds": elapsed,
                "elapsed_text": format_elapsed_time(elapsed),
                "transcript_only": transcript_only,
                "fraction": 1.0,
            })
            job.emit("complete", {
                "notes_markdown": notes_text,
                "preview_html": preview_html,
                "screenshots": [
                    {
                        "index": shot["index"],
                        "url": f"/api/sessions/{session.session_id}/screenshots/{shot['index']}?job={job_id}",
                        "caption": shot["caption"],
                    }
                    for shot in screenshots
                ],
                "has_screenshots": bool(screenshots),
                "export_filename": export_filename,
                "elapsed_text": format_elapsed_time(elapsed),
                "active_generation_id": new_id,
                "versions": _serialize_version_list(versions),
                "budget_status": ready_status,
                "chat_history": [],
            })

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        return JSONResponse({"job_id": job_id}, status_code=202)

    @app.get("/api/sessions/{session_id}/jobs/{job_id}/events")
    async def stream_job_events(session_id: str, job_id: str) -> StreamingResponse:
        session = get_session(session_id)
        with session.lock:
            job = session.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")

        async def _event_stream():
            cursor = 0
            while True:
                items, cursor, is_done = await asyncio.to_thread(job.wait_for_events, cursor, 15.0)
                if items:
                    for item in items:
                        payload_json = json.dumps(item["data"], ensure_ascii=False)
                        yield f"event: {item['event']}\ndata: {payload_json}\n\n"
                    if is_done:
                        break
                elif is_done:
                    break
                else:
                    yield ": ping\n\n"

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/sessions/{session_id}/screenshots/{index}")
    async def get_screenshot(session_id: str, index: int) -> Response:
        session = get_session(session_id)
        with session.lock:
            if index < 0 or index >= len(session.screenshots):
                raise HTTPException(status_code=404, detail="Screenshot not found.")
            shot = session.screenshots[index]
        return Response(content=shot["bytes"], media_type=shot["media_type"])

    @app.get("/api/sessions/{session_id}/export")
    async def export_html_notes(
        session_id: str,
        theme: str = DEFAULT_THEME,
        mode: str = "auto",
        download: bool = False,
    ) -> Response:
        session = get_session(session_id)
        with session.lock:
            raw_html = session.export_html
            base_filename = session.export_filename or "meeting_notes.html"

        if not raw_html:
            raise HTTPException(status_code=404, detail="No Meeting Notes generated yet.")

        theme_id = get_theme(theme).id
        themed_html = retheme_exported_html(
            raw_html,
            theme=theme_id,
            mode=mode,
            hide_picker=not download,
        )
        headers: dict[str, str] = {"Cache-Control": "no-store"}
        if download:
            stem = Path(base_filename).stem or "meeting_notes"
            raw_dl = f"{stem}.html" if theme_id == DEFAULT_THEME else f"{stem}_{theme_id}.html"
            dl_name = _sanitize_filename(raw_dl, "meeting_notes.html")
            headers["Content-Disposition"] = f'attachment; filename="{dl_name}"'

        return Response(content=themed_html, media_type="text/html; charset=utf-8", headers=headers)

    @app.post("/api/sessions/{session_id}/chat/attachments")
    async def upload_chat_attachment(
        session_id: str,
        file: UploadFile = File(...),
    ) -> JSONResponse:
        session = get_session(session_id)
        safe_name = _sanitize_filename(file.filename, "attachment.png")
        ext = Path(safe_name).suffix.lower()
        media_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }
        if ext not in media_map:
            await file.close()
            raise HTTPException(
                status_code=400,
                detail="Unsupported Chat Attachment type. Upload PNG, JPEG, WebP, or GIF images.",
            )

        att_id = uuid.uuid4().hex[:12]
        att_dir = session.temp_dir / "chat_attachments"
        att_dir.mkdir(parents=True, exist_ok=True)
        dest_path = att_dir / f"{att_id}_{safe_name}"

        total_bytes = 0
        with dest_path.open("wb") as out_fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                out_fh.write(chunk)
        await file.close()

        meta = {
            "id": att_id,
            "filename": safe_name,
            "media_type": media_map[ext],
            "size": total_bytes,
            "path": dest_path,
        }
        with session.lock:
            session.chat_attachments[att_id] = meta

        return JSONResponse({
            "id": att_id,
            "filename": safe_name,
            "media_type": media_map[ext],
            "size": total_bytes,
            "url": f"/api/sessions/{session.session_id}/chat-attachments/{att_id}",
        })

    @app.get("/api/sessions/{session_id}/chat-attachments/{attachment_id}")
    async def get_chat_attachment(session_id: str, attachment_id: str) -> FileResponse:
        session = get_session(session_id)
        with session.lock:
            meta = session.chat_attachments.get(attachment_id)
        if not meta:
            raise HTTPException(status_code=404, detail="Chat Attachment not found.")
        path = Path(meta["path"])
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Chat Attachment file missing.")
        return FileResponse(path, media_type=meta.get("media_type", "image/png"))

    @app.post("/api/sessions/{session_id}/chat/version")
    async def select_chat_version(
        session_id: str,
        payload: SelectVersionRequest,
    ) -> JSONResponse:
        session = get_session(session_id)
        with session.lock:
            selected_ctx = _find_version_by_id(session.notes_versions, payload.generation_id)
            if selected_ctx is None:
                raise HTTPException(status_code=404, detail="Requested Notes Version not found.")
            resolved_id = str(selected_ctx["generation_id"])
            session.active_generation_id = resolved_id
            session.meeting_context = selected_ctx
            selected_history = list(session.chat_histories.get(resolved_id, []))
            session.chat_history = selected_history
            default_status = PipelineService.format_qa_budget_status(
                None,
                version_label=str(selected_ctx.get("version_label") or ""),
            )
            status_text = session.qa_budget_statuses.get(resolved_id, default_status)
            serialized_history = _serialize_chat_history(session, selected_history)
            serialized_versions = _serialize_version_list(session.notes_versions)

        return JSONResponse({
            "active_generation_id": resolved_id,
            "versions": serialized_versions,
            "history": serialized_history,
            "budget_status": status_text,
            "starter_visible": not bool(selected_history),
        })

    @app.post("/api/sessions/{session_id}/chat")
    async def chat_with_meeting(session_id: str, payload: ChatRequest) -> JSONResponse:
        session = get_session(session_id)
        effective_key = (payload.api_key or "").strip() or resolved_defaults.api_key
        base_url = (payload.base_url or "").strip() or resolved_defaults.base_url
        model = (payload.model or "").strip() or resolved_defaults.model
        effort = payload.reasoning_effort or resolved_defaults.reasoning_effort

        with session.lock:
            versions = list(session.notes_versions)
            requested_id = payload.generation_id or session.active_generation_id
            active_ctx = _find_version_by_id(versions, requested_id)
            if active_ctx is None and versions:
                active_ctx = versions[-1]
            if active_ctx is None:
                active_ctx = session.meeting_context

            resolved_id = (
                str(active_ctx["generation_id"])
                if isinstance(active_ctx, dict) and active_ctx.get("generation_id")
                else (str(requested_id) if requested_id else None)
            )
            history_key = resolved_id or "__default__"
            if resolved_id and resolved_id in session.chat_histories:
                history_snapshot = list(session.chat_histories[resolved_id])
            elif not versions:
                history_snapshot = list(session.chat_history)
            else:
                history_snapshot = []

            resolved_attachments: list[str] = []
            for att_id in payload.attachment_ids:
                meta = session.chat_attachments.get(att_id)
                if meta and meta.get("path"):
                    resolved_attachments.append(str(meta["path"]))
            for raw_att in payload.attachments:
                if raw_att:
                    resolved_attachments.append(str(raw_att))

        qa_kwargs: dict[str, Any] = {
            "output_language": None,
            "reasoning_effort": effort,
        }
        if resolved_attachments:
            qa_kwargs["attachments"] = resolved_attachments

        result = await asyncio.to_thread(
            resolved_pipeline.query_meeting_safe,
            payload.question,
            history_snapshot,
            active_ctx,
            base_url,
            effective_key,
            model,
            **qa_kwargs,
        )
        reply, updated_history = result

        has_valid_ctx = PipelineService._is_valid_meeting_context(active_ctx)
        if has_valid_ctx:
            budget_report = getattr(result, "budget_report", None)
            version_label = (
                str(active_ctx.get("version_label") or "")
                if isinstance(active_ctx, dict)
                else ""
            )
            status_text = PipelineService.format_qa_budget_status(
                budget_report,
                version_label=version_label,
            )
        else:
            status_text = ""

        with session.lock:
            if resolved_id:
                session.active_generation_id = resolved_id
                session.chat_histories[resolved_id] = list(updated_history)
                if status_text:
                    session.qa_budget_statuses[resolved_id] = status_text
            else:
                session.chat_histories[history_key] = list(updated_history)
                if status_text:
                    session.qa_budget_statuses[history_key] = status_text
            if active_ctx is not None:
                session.meeting_context = active_ctx
            session.chat_history = list(updated_history)
            serialized_history = _serialize_chat_history(session, updated_history)

        return JSONResponse({
            "reply": reply,
            "history": serialized_history,
            "budget_status": status_text,
            "active_generation_id": resolved_id,
            "starter_visible": bool(has_valid_ctx and not updated_history),
        })

    @app.delete("/api/sessions/{session_id}/chat")
    async def clear_chat(session_id: str) -> JSONResponse:
        session = get_session(session_id)
        with session.lock:
            active_ctx = _find_version_by_id(
                session.notes_versions, session.active_generation_id
            )
            if active_ctx is None and session.notes_versions:
                active_ctx = session.notes_versions[-1]
            resolved_id = (
                str(active_ctx["generation_id"])
                if isinstance(active_ctx, dict) and active_ctx.get("generation_id")
                else session.active_generation_id
            )
            if resolved_id:
                session.chat_histories[resolved_id] = []
                version_label = (
                    str(active_ctx.get("version_label") or "")
                    if isinstance(active_ctx, dict)
                    else ""
                )
                ready_status = PipelineService.format_qa_budget_status(
                    None,
                    version_label=version_label,
                )
                session.qa_budget_statuses[resolved_id] = ready_status
            else:
                ready_status = ""
            session.chat_history = []
        return JSONResponse({
            "history": [],
            "budget_status": ready_status,
            "active_generation_id": resolved_id,
            "starter_visible": bool(active_ctx is not None or resolved_id),
        })

    @app.post("/api/obsidian/browse")
    async def browse_obsidian_folder(
        payload: ObsidianBrowseRequest | None = None,
    ) -> JSONResponse:
        vault_path = payload.vault_path if payload is not None else ""
        result = await asyncio.to_thread(pick_obsidian_folder, vault_path)
        return JSONResponse(result)

    @app.post("/api/sessions/{session_id}/obsidian/prepare")
    async def prepare_obsidian(
        session_id: str,
        payload: ObsidianPrepareRequest,
    ) -> JSONResponse:
        session = get_session(session_id)
        effective_key = (payload.api_key or "").strip() or resolved_defaults.api_key
        base_url = (payload.base_url or "").strip() or resolved_defaults.base_url
        model = (payload.model or "").strip() or resolved_defaults.model
        effort = payload.reasoning_effort or resolved_defaults.reasoning_effort

        with session.lock:
            active_ctx = _find_version_by_id(
                session.notes_versions, session.active_generation_id
            )
            if active_ctx is None and session.notes_versions:
                active_ctx = session.notes_versions[-1]
            if active_ctx is None:
                active_ctx = session.meeting_context
            resolved_id = (
                str(active_ctx["generation_id"])
                if isinstance(active_ctx, dict) and active_ctx.get("generation_id")
                else session.active_generation_id
            )
            if resolved_id and resolved_id in session.chat_histories:
                chat_history = list(session.chat_histories[resolved_id])
            else:
                chat_history = list(session.chat_history)

        if not _has_exportable_notes(active_ctx):
            raise HTTPException(
                status_code=400,
                detail="Please generate Meeting Notes first before preparing an Obsidian export.",
            )

        try:
            prepared = await asyncio.to_thread(
                resolved_pipeline.prepare_obsidian_export,
                payload.vault_path,
                meeting_context=active_ctx,
                chat_history=chat_history,
                base_url=base_url,
                api_key=effective_key,
                model=model,
                output_language=payload.output_language,
                reasoning_effort=effort,
                attachment_prefix=payload.attachment_prefix,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Could not prepare Obsidian export: {exc}",
            ) from exc

        with session.lock:
            session.obsidian_pending_export = prepared

        exists = bool(prepared.get("exists"))
        target_dir = str(prepared.get("target_dir") or "")
        return JSONResponse({
            "status": "prepared",
            "target_dir": target_dir,
            "notes_filename": str(prepared.get("notes_filename") or ""),
            "screenshot_count": int(prepared.get("screenshot_count") or 0),
            "default_attachment_prefix": str(prepared.get("default_attachment_prefix") or "screenshot"),
            "faq_filename": str(prepared.get("faq_filename") or ""),
            "faq_markdown": str(prepared.get("faq_markdown") or ""),
            "exists": exists,
            "status_markdown": format_obsidian_prepare_status(prepared),
            "overwrite_warning_markdown": (
                format_obsidian_overwrite_warning(target_dir) if exists else ""
            ),
        })

    @app.post("/api/sessions/{session_id}/obsidian/export")
    async def confirm_obsidian_export(
        session_id: str,
        payload: ObsidianExportRequest,
    ) -> JSONResponse:
        session = get_session(session_id)
        with session.lock:
            pending_export = session.obsidian_pending_export

        if not isinstance(pending_export, dict) or not pending_export.get("vault_path"):
            raise HTTPException(
                status_code=400,
                detail="No prepared Obsidian export found. Click Prepare Obsidian Export first.",
            )

        overwrite = bool(pending_export.get("exists", False))
        cleaned_faq = (
            payload.faq_markdown
            if (payload.faq_markdown is not None and str(payload.faq_markdown).strip())
            else ""
        )

        try:
            result = await asyncio.to_thread(
                resolved_pipeline.export_to_obsidian,
                pending_export,
                attachment_prefix=payload.attachment_prefix,
                faq_markdown=cleaned_faq,
                overwrite=overwrite,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Obsidian export failed: {exc}",
            ) from exc

        if result.get("status") == "conflict" or not result.get("written"):
            updated_pending = {**pending_export, "exists": True}
            with session.lock:
                session.obsidian_pending_export = updated_pending
            target_dir = str(result.get("target_dir") or pending_export.get("target_dir") or "")
            return JSONResponse({
                "status": "conflict",
                "target_dir": target_dir,
                "message": "Target folder state changed before export. Review the warning below and confirm again or Cancel.",
                "overwrite_warning_markdown": format_obsidian_overwrite_warning(target_dir),
            })

        with session.lock:
            session.obsidian_pending_export = None

        json_result = {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in result.items()
        }
        json_result["status"] = "exported"
        json_result["message"] = format_obsidian_export_success(result)
        return JSONResponse(json_result)

    @app.delete("/api/sessions/{session_id}/obsidian/pending")
    async def cancel_obsidian_export(session_id: str) -> JSONResponse:
        session = get_session(session_id)
        with session.lock:
            session.obsidian_pending_export = None
        return JSONResponse({
            "status": "canceled",
            "message": "Obsidian export canceled. No files were written or modified.",
        })

    @app.post("/api/sessions/{session_id}/reset")
    async def reset_session(session_id: str) -> JSONResponse:
        session = get_session(session_id)
        with session.lock:
            session.recording_path = None
            session.recording_name = None
            session.recording_size = 0
            session.transcript_path = None
            session.transcript_name = None
            session.transcript_size = 0
            session.meeting_context = None
            session.notes_versions = []
            session.active_generation_id = None
            session.chat_histories = {}
            session.qa_budget_statuses = {}
            session.chat_attachments = {}
            session.obsidian_pending_export = None
            session.chat_history = []
            session.notes_markdown = ""
            session.preview_html = ""
            session.export_html = ""
            session.export_filename = "meeting_notes.html"
            session.screenshots = []
            session.active_job_id = None
            if session.temp_dir.exists():
                for child in session.temp_dir.iterdir():
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
        return JSONResponse({"ok": True})

    return app


class MeetingNotesWebApp:
    """Web application host and port lifecycle manager."""

    def __init__(
        self,
        *,
        llm_service: LLMService | None = None,
        video_service: VideoService | None = None,
        notes_service: NotesService | None = None,
        pipeline_service: PipelineService | None = None,
    ):
        self.defaults = ProxyDefaults.from_env()
        self.app = create_web_app(
            llm_service=llm_service,
            video_service=video_service,
            notes_service=notes_service,
            pipeline_service=pipeline_service,
            defaults=self.defaults,
        )

    @staticmethod
    def find_available_port(start: int = 7860, end: int = 7870, host: str = "127.0.0.1") -> int:
        for port in range(start, end + 1):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                try:
                    sock.bind((host, port))
                    return port
                except OSError:
                    continue
        raise OSError(f"Cannot find empty port in range: {start}-{end}.")

    def launch(self) -> None:
        server_name = os.getenv("MEETING_NOTES_HOST", "127.0.0.1")
        server_port = self.find_available_port(7860, 7870, host=server_name)
        print(f"Meeting Notes Helper running at http://{server_name}:{server_port}")
        uvicorn.run(self.app, host=server_name, port=server_port, log_level="info")
