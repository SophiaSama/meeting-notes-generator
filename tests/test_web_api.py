"""FastAPI HTTP and SSE seam tests for the modern web workspace."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
from typing import Any
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import gradio as gr
from PIL import Image
import pytest

from meeting_notes.bootstrap import ProxyDefaults
from meeting_notes.notes import NotesService
from meeting_notes.pipeline import MeetingContext, PipelineService
from meeting_notes.themes import THEMES
from meeting_notes.video import VideoService
from meeting_notes.web import (
    _MACOS_FOLDER_PICKER_SCRIPT,
    create_web_app,
    pick_obsidian_folder,
)
from tests.conftest import FakeLLMService


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    event_name = "message"
    data_lines: list[str] = []
    for line in raw.splitlines():
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
        elif line == "" and data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
            event_name = "message"
            data_lines = []
    return events


class _StubVideoService(VideoService):
    def __init__(self):
        pass

    def get_video_info(self, video_path: str) -> dict[str, Any]:
        return {"duration": 120.0, "resolution": "1280x720", "fps": 30.0}

    def extract_frames(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [{"base64_jpeg": "abcd" * 200}]


def test_index_and_config_never_leak_raw_api_key_and_main_ui_has_no_art_themes():
    defaults = ProxyDefaults(
        base_url="https://api.example.com/v1",
        api_key="sk-super-secret-value-9999",
        model="gpt-4o-mini",
        reasoning_effort="low",
    )
    client = TestClient(create_web_app(llm_service=FakeLLMService(), defaults=defaults))

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert '<meta name="color-scheme" content="light dark">' in index_resp.text
    assert "data-art-theme" not in index_resp.text
    assert client.get("/static/app.js").headers.get("cache-control") == "no-cache"
    assert client.get("/static/styles.css").headers.get("cache-control") == "no-cache"

    cfg = client.get("/api/config").json()
    serialized = json.dumps(cfg)
    assert "sk-super-secret-value-9999" not in serialized
    assert cfg["provider"]["api_key_configured"] is True
    assert cfg["provider"]["api_key_masked"] == "sk-s...9999"
    assert {t["id"] for t in cfg["themes"]} == set(THEMES)
    assert "Executive Summary" in cfg["notes_styles"]
    assert "English" in cfg["languages"]


def test_test_connection_supports_server_default_fallback_and_failure():
    defaults = ProxyDefaults(
        base_url="https://api.example.com/v1",
        api_key="sk-env-secret-1234",
        model="gpt-4o-mini",
        reasoning_effort="none",
    )
    fake_llm = FakeLLMService(reply="ok")
    client = TestClient(create_web_app(llm_service=fake_llm, defaults=defaults))

    ok_resp = client.post(
        "/api/test-connection",
        json={"base_url": "", "api_key": "", "model": "", "reasoning_effort": "none"},
    ).json()
    assert ok_resp["ok"] is True
    assert ok_resp["model"] == "gpt-4o-mini"
    assert fake_llm.calls[-1]["kwargs"]["api_key"] == "sk-env-secret-1234"

    fake_llm.call_llm = MagicMock(side_effect=RuntimeError("401 Unauthorized"))
    fail_resp = client.post(
        "/api/test-connection",
        json={"base_url": "https://api.example.com/v1", "api_key": "bad-key", "model": "m"},
    ).json()
    assert fail_resp["ok"] is False
    assert fail_resp["message"].startswith("❌")


def test_single_source_mutual_exclusion_duplicate_notice_and_delete(tmp_path: Path):
    pipeline = MagicMock(spec=PipelineService)
    pipeline.llm_service = FakeLLMService()
    pipeline.video_service = _StubVideoService()
    pipeline.notes_service = NotesService()
    pipeline.lookup_duplicate.return_value = {
        "first_seen": "2026-11-01",
        "minutes_name": "sync.minutes.md",
    }
    pipeline.recommend_capture_settings.return_value = {
        "interval_seconds": 30,
        "max_frames": 4,
        "estimated_request_bytes": 1_500_000,
        "budget_bytes": 9_000_000,
    }

    client = TestClient(create_web_app(pipeline_service=pipeline))
    sid = client.post("/api/sessions").json()["session_id"]

    rec_resp = client.post(
        f"/api/sessions/{sid}/upload",
        files={"file": ("sync.mp4", b"fake-mp4-bytes", "video/mp4")},
        data={"kind": "auto"},
    ).json()
    assert rec_resp["kind"] == "recording"
    assert rec_resp["has_recording"] is True
    assert rec_resp["has_transcript"] is False
    assert rec_resp["transcript_only"] is False
    assert rec_resp["duplicate"]["detected"] is True
    assert rec_resp["recommendation"]["max_frames"] == 4

    # Uploading a Transcript strictly clears Recording
    tx_resp = client.post(
        f"/api/sessions/{sid}/upload",
        files={"file": ("notes.txt", b"Hello team", "text/plain")},
        data={"kind": "auto"},
    ).json()
    assert tx_resp["kind"] == "transcript"
    assert tx_resp["has_recording"] is False
    assert tx_resp["has_transcript"] is True
    assert tx_resp["transcript_only"] is True

    del_resp = client.delete(f"/api/sessions/{sid}/upload/transcript").json()
    assert del_resp["has_recording"] is False
    assert del_resp["has_transcript"] is False
    assert del_resp["transcript_only"] is False


def test_generate_sse_screenshots_and_export_preview_vs_download(tmp_path: Path):
    shot_path = tmp_path / "shot.png"
    Image.new("RGB", (160, 90), (30, 70, 120)).save(shot_path)
    pil_shot = Image.new("RGB", (160, 90), (90, 40, 100))

    notes_svc = NotesService()
    raw_export = notes_svc.build_html_notes(
        "## Key Decisions\n- Shipped fast web UI.",
        [],
        {"filename": "weekly_sync.mp4", "duration_str": "2:00"},
        "gpt-4o-mini",
        theme="default",
    )

    pipeline = MagicMock(spec=PipelineService)
    pipeline.llm_service = FakeLLMService()
    pipeline.video_service = _StubVideoService()
    pipeline.notes_service = notes_svc
    pipeline._is_valid_meeting_context.return_value = True

    def fake_run(*args, **kwargs):
        prog = kwargs["progress"]
        prog(0.15, desc="Extracting frames")
        prog(0.45, desc="Transcribing")
        prog(0.75, desc="Summarizing")
        prog(1.0, desc="Done!")
        ctx = MeetingContext(
            markdown_notes="## Key Decisions\n- Shipped fast web UI.",
            transcript_evidence="Alice: Shipped fast web UI.",
            meeting_title="Weekly Sync",
            source_type="video",
            model="gpt-4o-mini",
            output_language="English",
        )
        return (
            [pil_shot, (str(shot_path), "Slide 2")],
            "## Key Decisions\n- Shipped fast web UI.",
            raw_export,
            str(tmp_path / "weekly_sync_meeting_notes.html"),
            ctx,
        )

    pipeline.run_pipeline_safe.side_effect = fake_run

    client = TestClient(create_web_app(pipeline_service=pipeline))
    sid = client.post("/api/sessions").json()["session_id"]

    job_id = client.post(
        f"/api/sessions/{sid}/generate",
        json={"base_url": "https://api.example.com/v1", "api_key": "k", "model": "gpt-4o-mini"},
    ).json()["job_id"]

    events = _parse_sse(client.get(f"/api/sessions/{sid}/jobs/{job_id}/events").text)
    stages = [d["stage"] for name, d in events if name == "progress"]
    assert stages == [
        "Extracting Screenshots",
        "Extracting Screenshots",
        "Transcribing",
        "Summarizing",
        "Done",
        "Done",
    ]
    complete = next(d for name, d in events if name == "complete")
    assert complete["has_screenshots"] is True
    assert len(complete["screenshots"]) == 2
    assert "theme-picker" not in complete["preview_html"]
    assert "<style" not in complete["preview_html"].lower()
    assert "<h2>Key Decisions</h2>" in complete["preview_html"]

    # Both PIL.Image and (path, caption) screenshots are served
    assert client.get(f"/api/sessions/{sid}/screenshots/0").status_code == 200
    assert client.get(f"/api/sessions/{sid}/screenshots/1").status_code == 200

    # Export preview hides picker; export download preserves picker and sets attachment header
    preview_resp = client.get(f"/api/sessions/{sid}/export?theme=ink-wash&mode=dark&download=false")
    assert preview_resp.status_code == 200
    assert 'data-art-theme="ink-wash"' in preview_resp.text
    assert 'data-mode="dark"' in preview_resp.text
    assert ".theme-picker{display:none!important;}" in preview_resp.text

    dl_resp = client.get(f"/api/sessions/{sid}/export?theme=ukiyo-e&mode=light&download=true")
    assert dl_resp.status_code == 200
    assert "attachment;" in dl_resp.headers["content-disposition"]
    assert "ukiyo-e.html" in dl_resp.headers["content-disposition"]
    assert 'data-art-theme="ukiyo-e"' in dl_resp.text
    assert 'data-mode="light"' in dl_resp.text
    assert '<option value="ukiyo-e" selected>' in dl_resp.text
    assert '<option value="light" selected>' in dl_resp.text
    assert ".theme-picker{display:none!important;}" not in dl_resp.text


def test_generate_error_classifies_gr_error():
    pipeline = MagicMock(spec=PipelineService)
    pipeline.llm_service = FakeLLMService()
    pipeline.video_service = _StubVideoService()
    pipeline.notes_service = NotesService()
    pipeline.run_pipeline_safe.side_effect = gr.Error("Please upload a video file or a transcript file first.")

    client = TestClient(create_web_app(pipeline_service=pipeline))
    sid = client.post("/api/sessions").json()["session_id"]
    job_id = client.post(
        f"/api/sessions/{sid}/generate",
        json={"base_url": "https://api.example.com/v1", "api_key": "k", "model": "gpt-4o-mini"},
    ).json()["job_id"]

    events = _parse_sse(client.get(f"/api/sessions/{sid}/jobs/{job_id}/events").text)
    err = next(d for name, d in events if name == "error")
    assert err["cause"] == "Missing Recording or Transcript."
    assert "Add a Recording or Transcript" in err["fix"]


def test_obsidian_browse_picker_outcomes_and_macos_dry_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    client = TestClient(create_web_app())

    monkeypatch.setattr(
        "meeting_notes.web.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=f"{tmp_path}/\n", stderr=""),
    )
    ok_resp = client.post("/api/obsidian/browse", json={"vault_path": str(tmp_path)})
    assert ok_resp.status_code == 200
    assert ok_resp.json()["status"] == "selected"
    assert ok_resp.json()["path"] == str(tmp_path)

    monkeypatch.setattr(
        "meeting_notes.web.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="execution error: (-128)"),
    )
    cancel_res = pick_obsidian_folder("")
    assert cancel_res["status"] == "canceled"

    monkeypatch.setattr(
        "meeting_notes.web.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="NSOpenPanel failed: permission denied"),
    )
    err_res = pick_obsidian_folder("")
    assert err_res["status"] == "unavailable"
    assert "manually" in err_res["message"].lower()

    def raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(["osascript"], 60)

    monkeypatch.setattr("meeting_notes.web.subprocess.run", raise_timeout)
    to_res = pick_obsidian_folder("")
    assert to_res["status"] == "timeout"

    def raise_not_found(*args, **kwargs):
        raise FileNotFoundError("osascript not found")

    monkeypatch.setattr("meeting_notes.web.subprocess.run", raise_not_found)
    fnf_res = pick_obsidian_folder("")
    assert fnf_res["status"] == "unavailable"


def test_macos_folder_picker_dry_run(tmp_path: Path):
    if sys.platform != "darwin":
        pytest.skip("macOS-specific AppKit NSOpenPanel dry-run check")
    scpt_path = tmp_path / "picker.scpt"
    compiled = subprocess.run(
        ["osacompile", "-o", str(scpt_path), "-"],
        input=_MACOS_FOLDER_PICKER_SCRIPT,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stderr

    real_dry = subprocess.run(
        ["osascript", "-e", _MACOS_FOLDER_PICKER_SCRIPT, str(tmp_path), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if real_dry.returncode != 0 and "com.apple.view-bridge" in real_dry.stderr and "Connection invalid" in real_dry.stderr:
        pytest.skip("macOS WindowServer view-bridge XPC blocked inside sandbox; syntax compiled cleanly")
    assert real_dry.returncode == 0, real_dry.stderr
    assert real_dry.stdout.strip() == str(tmp_path)


def test_obsidian_prepare_conflict_reconfirm_and_cancel_api(tmp_path: Path):
    vault = tmp_path / "Vault"
    vault.mkdir()
    tx = tmp_path / "sync.txt"
    tx.write_text("[00:01:00] Alice: Ship obsidian export.", encoding="utf-8")

    pipeline = PipelineService(
        FakeLLMService(reply="# Launch Sync\n\n## Summary\nShip obsidian export."),
        _StubVideoService(),
        NotesService(),
    )
    client = TestClient(create_web_app(pipeline_service=pipeline))
    sid = client.post("/api/sessions").json()["session_id"]

    # Guarded before generation
    pre = client.post(
        f"/api/sessions/{sid}/obsidian/prepare",
        json={"vault_path": str(vault)},
    )
    assert pre.status_code == 400

    with tx.open("rb") as fh:
        assert client.post(
            f"/api/sessions/{sid}/upload",
            files={"file": (tx.name, fh, "text/plain")},
            data={"kind": "transcript"},
        ).status_code == 200
    job_id = client.post(
        f"/api/sessions/{sid}/generate",
        json={"base_url": "https://api.example.com/v1", "api_key": "k", "model": "gpt-4o-mini"},
    ).json()["job_id"]
    events = _parse_sse(client.get(f"/api/sessions/{sid}/jobs/{job_id}/events").text)
    assert any(name == "complete" for name, _ in events)

    prep = client.post(
        f"/api/sessions/{sid}/obsidian/prepare",
        json={"vault_path": str(vault), "attachment_prefix": "slide"},
    )
    assert prep.status_code == 200
    prep_data = prep.json()
    assert prep_data["status"] == "prepared"
    assert prep_data["exists"] is False

    # Simulate target folder created between prepare and confirm -> conflict
    target_dir = Path(prep_data["target_dir"])
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "keep_me.md").write_text("keep", encoding="utf-8")

    conflict = client.post(
        f"/api/sessions/{sid}/obsidian/export",
        json={"attachment_prefix": "slide", "faq_markdown": ""},
    )
    assert conflict.status_code == 200
    assert conflict.json()["status"] == "conflict"
    assert "already exists" in conflict.json()["overwrite_warning_markdown"].lower()

    # Confirm again after warning -> succeeds and preserves keep_me.md
    exported = client.post(
        f"/api/sessions/{sid}/obsidian/export",
        json={"attachment_prefix": "slide", "faq_markdown": ""},
    )
    assert exported.status_code == 200
    assert exported.json()["status"] == "exported"
    assert (target_dir / "keep_me.md").read_text(encoding="utf-8") == "keep"

    # Prepare again then cancel -> clears pending state without writing
    assert client.post(
        f"/api/sessions/{sid}/obsidian/prepare",
        json={"vault_path": str(vault)},
    ).status_code == 200
    canceled = client.delete(f"/api/sessions/{sid}/obsidian/pending")
    assert canceled.status_code == 200
    assert canceled.json()["status"] == "canceled"
    assert client.post(
        f"/api/sessions/{sid}/obsidian/export",
        json={"attachment_prefix": "slide", "faq_markdown": ""},
    ).status_code == 400


def test_chat_attachment_upload_serve_and_multimodal_turn(tmp_path: Path):
    tx = tmp_path / "chat.txt"
    tx.write_text("[00:01:00] Alice: Reviewed UI screenshot.", encoding="utf-8")
    llm = FakeLLMService(reply="Reviewed the attached image.")
    pipeline = PipelineService(llm, _StubVideoService(), NotesService())
    client = TestClient(create_web_app(pipeline_service=pipeline))
    sid = client.post("/api/sessions").json()["session_id"]

    with tx.open("rb") as fh:
        client.post(
            f"/api/sessions/{sid}/upload",
            files={"file": (tx.name, fh, "text/plain")},
            data={"kind": "transcript"},
        )
    job_id = client.post(
        f"/api/sessions/{sid}/generate",
        json={"base_url": "https://api.example.com/v1", "api_key": "k", "model": "gpt-4o-mini"},
    ).json()["job_id"]
    _parse_sse(client.get(f"/api/sessions/{sid}/jobs/{job_id}/events").text)

    bad_up = client.post(
        f"/api/sessions/{sid}/chat/attachments",
        files={"file": ("note.txt", b"hello", "text/plain")},
    )
    assert bad_up.status_code == 400

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 120, 40)).save(buf, format="PNG")
    up = client.post(
        f"/api/sessions/{sid}/chat/attachments",
        files={"file": ("shot.png", buf.getvalue(), "image/png")},
    )
    assert up.status_code == 200
    att = up.json()
    assert att["url"].startswith(f"/api/sessions/{sid}/chat-attachments/")
    assert client.get(att["url"]).status_code == 200

    turn = client.post(
        f"/api/sessions/{sid}/chat",
        json={
            "question": "Describe the attached image",
            "attachment_ids": [att["id"]],
            "base_url": "https://api.example.com/v1",
            "api_key": "k",
            "model": "gpt-4o-mini",
        },
    )
    assert turn.status_code == 200
    data = turn.json()
    assert len(data["history"]) == 2
    assert data["history"][0]["attachments"][0]["url"] == att["url"]
    assert "Describe the attached image" in data["history"][0]["content"]
    assert data["budget_status"]
