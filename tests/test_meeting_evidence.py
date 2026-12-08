"""Seam tests for persisted meeting evidence and Ticket 03 MCP tools."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import pytest

import mcp_server
from meeting_notes.notes import NotesService
from meeting_notes.pipeline import PipelineService
from tests.conftest import FakeLLMService, FakeVideoService


def _wire_mcp_pipeline(monkeypatch, *, reply: str | None = None) -> tuple[PipelineService, FakeLLMService]:
    llm = FakeLLMService(reply=reply) if reply is not None else FakeLLMService()
    video = FakeVideoService(llm)
    notes = NotesService()
    pipeline = PipelineService(llm, video, notes)
    monkeypatch.setattr(mcp_server, "_llm", llm)
    monkeypatch.setattr(mcp_server, "_video", video)
    monkeypatch.setattr(mcp_server, "_notes", notes)
    monkeypatch.setattr(mcp_server, "_pipeline", pipeline)
    return pipeline, llm


def test_run_pipeline_persists_evidence_for_recording(monkeypatch, pipeline, synthetic_video):
    def fake_local_ocr(frames):
        for idx, frame in enumerate(frames, start=1):
            frame["ocr_text"] = f"Slide {idx} Q4 Revenue"
            frame["ocr_keywords"] = ["slide", "revenue", f"q4_{idx}"]
        return {"available": True, "engine": "local-test"}

    monkeypatch.setattr(pipeline.video_service, "enrich_frames_with_ocr", fake_local_ocr)
    monkeypatch.setenv("LLM_OCR_MODEL", "dummy-ocr-model")
    orig_call = pipeline.llm_service.call_llm

    def fake_call_llm(messages, **kwargs):
        prompt = (kwargs.get("system_prompt") or "").lower()
        if "ocr extraction assistant" in prompt:
            raise RuntimeError("trigger local fallback")
        return orig_call(messages, **kwargs)

    pipeline.llm_service.call_llm = fake_call_llm

    result = pipeline.run_pipeline(
        str(synthetic_video),
        "http://localhost:4000",
        "test-key",
        "gpt-4o",
        interval_seconds=2,
        max_frames=8,
        notes_style="Technical Minutes",
        output_language="Japanese",
    )

    minutes_dir = Path.cwd() / "artifacts" / "meeting_minutes"
    minutes_files = list(minutes_dir.glob("*.minutes.md"))
    evidence_files = list(minutes_dir.glob("*.evidence.json"))
    assert len(minutes_files) == 1
    assert len(evidence_files) == 1

    minutes_path = minutes_files[0]
    evidence_path = evidence_files[0]
    assert evidence_path.name == minutes_path.name.replace(".minutes.md", ".evidence.json")
    assert result.meeting_context is not None
    assert result.meeting_context["evidence_path"] == str(evidence_path)

    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert evidence["schema_version"] == 1
    assert evidence["source_type"] == "recording"
    assert evidence["source_filename"].startswith("team_sync_")
    assert evidence["minutes_file"] == minutes_path.name
    assert evidence["transcript_path"] is not None
    assert Path(evidence["transcript_path"]).is_file()
    assert evidence["transcript_text"] is None
    assert evidence["notes_style"] == "Technical Minutes"
    assert evidence["output_language"] == "Japanese"
    datetime.fromisoformat(evidence["generated_at"])

    assert evidence["screenshots_dir"] is not None
    assert Path(evidence["screenshots_dir"]).is_dir()
    assert len(evidence["screenshots"]) == 2
    for expected_idx, shot in enumerate(evidence["screenshots"], start=1):
        assert shot["index"] == expected_idx
        assert shot["timestamp"]
        assert Path(shot["image_path"]).is_file()
        assert Path(shot["image_path"]).parent == Path(evidence["screenshots_dir"])
        assert shot["ocr_text"] == f"Slide {expected_idx} Q4 Revenue"
        assert shot["keywords"] == ["slide", "revenue", f"q4_{expected_idx}"]


def test_run_pipeline_persists_inline_evidence_for_transcript_only(monkeypatch, pipeline, tmp_path):
    long_transcript = "\n\n".join(
        [
            "[Chunk 1]\nKickoff and roadmap priorities.",
            "[Chunk 2]\nDecision: Ship evidence persistence in v1.",
            "[Chunk 3]\nAction: Alice updates the plugin MCP tools.",
        ]
    )
    transcript_path = tmp_path / "roadmap_sync.transcript.txt"
    transcript_path.write_text(long_transcript, encoding="utf-8")

    # Force map-reduce so we verify full raw transcript is persisted, not only digest.
    monkeypatch.setenv("LLM_NOTES_MAP_REDUCE_TRIGGER_CHARS", "50")

    def fake_call_llm(messages, **kwargs):
        system_prompt = (kwargs.get("system_prompt") or "").lower()
        if "transcript segment analyst" in system_prompt:
            return "- Segment summary"
        if "meeting transcript synthesizer" in system_prompt:
            return "## Condensed Transcript Digest\n- Digest"
        return "## Executive Summary\nFinal notes."

    pipeline.llm_service.call_llm = fake_call_llm

    result = pipeline.run_pipeline(
        None,
        "http://localhost:4000",
        "test-key",
        "gpt-4o",
        interval_seconds=30,
        max_frames=8,
        notes_style="Action Items Focus",
        output_language="English",
        transcript_file=str(transcript_path),
    )

    minutes_dir = Path.cwd() / "artifacts" / "meeting_minutes"
    evidence_path = minutes_dir / "roadmap_sync.transcript.evidence.json"
    assert evidence_path.is_file()
    assert result.meeting_context["evidence_path"] == str(evidence_path)

    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert evidence["schema_version"] == 1
    assert evidence["source_type"] == "transcript"
    assert evidence["source_filename"] == "roadmap_sync.transcript.txt"
    assert evidence["minutes_file"] == "roadmap_sync.transcript.minutes.md"
    assert evidence["transcript_path"] is None
    assert evidence["transcript_text"] == long_transcript
    assert evidence["screenshots_dir"] is None
    assert evidence["screenshots"] == []
    assert evidence["notes_style"] == "Action Items Focus"
    assert evidence["output_language"] == "English"
    datetime.fromisoformat(evidence["generated_at"])


def test_run_pipeline_isolates_evidence_under_meeting_notes_data_dir(
    monkeypatch, tmp_path
):
    cwd_dir = tmp_path / "repo"
    data_dir = tmp_path / "plugin_data"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)
    monkeypatch.setenv("MEETING_NOTES_DATA_DIR", str(data_dir))

    transcript_path = tmp_path / "isolated_call.txt"
    transcript_path.write_text("Speaker A: Isolated check.", encoding="utf-8")

    llm = FakeLLMService(reply="## Executive Summary\nIsolated.")
    pipeline = PipelineService(llm, FakeVideoService(llm), NotesService())
    result = pipeline.run_pipeline(
        None,
        "http://localhost:4000",
        "test-key",
        "gpt-4o",
        interval_seconds=30,
        max_frames=8,
        notes_style="Executive Summary",
        output_language="English",
        transcript_file=str(transcript_path),
    )

    expected_evidence = data_dir / "artifacts" / "meeting_minutes" / "isolated_call.evidence.json"
    assert expected_evidence.is_file()
    assert result.meeting_context["evidence_path"] == str(expected_evidence)
    assert not (cwd_dir / "artifacts").exists()


def test_mcp_generate_and_get_meeting_evidence_recording_seam(
    monkeypatch, isolated_cwd, synthetic_video
):
    _wire_mcp_pipeline(monkeypatch)

    gen_raw = mcp_server.generate_meeting_notes(
        video_path=str(synthetic_video),
        interval_seconds=2,
        max_frames=8,
        base_url="http://localhost:4000",
        api_key="test-key",
        model="gpt-4o",
    )
    gen_data = json.loads(gen_raw)
    assert Path(gen_data["minutes_path"]).is_file()
    assert Path(gen_data["evidence_path"]).is_file()
    assert gen_data["screenshots_dir"]
    assert Path(gen_data["screenshots_dir"]).is_dir()
    assert gen_data["screenshots_count"] == 2

    # Default latest resolution hydrates transcript_text from transcript_path.
    ev_latest = json.loads(mcp_server.get_meeting_evidence())
    assert ev_latest["schema_version"] == 1
    assert ev_latest["source_type"] == "recording"
    assert "welcome to the test meeting" in ev_latest["transcript_text"].lower()
    assert Path(ev_latest["transcript_path"]).is_file()
    assert len(ev_latest["screenshots"]) == 2
    assert all(Path(s["image_path"]).is_file() for s in ev_latest["screenshots"])

    # Explicit minutes_file by filename and by absolute path both resolve.
    minutes_name = Path(gen_data["minutes_path"]).name
    ev_by_name = json.loads(mcp_server.get_meeting_evidence(minutes_name))
    ev_by_abs = json.loads(mcp_server.get_meeting_evidence(gen_data["minutes_path"]))
    assert ev_by_name["minutes_file"] == minutes_name
    assert ev_by_abs["minutes_file"] == minutes_name
    assert ev_by_name["transcript_text"] == ev_latest["transcript_text"]


def test_mcp_get_meeting_evidence_selects_explicit_vs_latest_and_handles_errors(
    monkeypatch, isolated_cwd, tmp_path
):
    _wire_mcp_pipeline(monkeypatch, reply="## Executive Summary\nNotes.")

    tx1 = tmp_path / "first_meeting.txt"
    tx1.write_text("First meeting transcript content.", encoding="utf-8")
    res1 = json.loads(
        mcp_server.generate_meeting_notes(
            transcript_path=str(tx1),
            base_url="http://localhost:4000",
            api_key="test-key",
            model="gpt-4o",
        )
    )
    assert res1["screenshots_dir"] is None
    assert Path(res1["evidence_path"]).is_file()

    time.sleep(0.05)

    tx2 = tmp_path / "second_meeting.txt"
    tx2.write_text("Second meeting transcript content.", encoding="utf-8")
    mcp_server.generate_meeting_notes(
        transcript_path=str(tx2),
        base_url="http://localhost:4000",
        api_key="test-key",
        model="gpt-4o",
    )

    latest_ev = json.loads(mcp_server.get_meeting_evidence())
    assert latest_ev["source_filename"] == "second_meeting.txt"
    assert latest_ev["transcript_text"] == "Second meeting transcript content."

    first_ev = json.loads(mcp_server.get_meeting_evidence("first_meeting.minutes.md"))
    assert first_ev["source_filename"] == "first_meeting.txt"
    assert first_ev["transcript_text"] == "First meeting transcript content."

    # Missing explicit file -> Error
    err_missing = mcp_server.get_meeting_evidence("does_not_exist.minutes.md")
    assert err_missing.startswith("Error:")

    # Minutes file without sidecar evidence -> Error
    legacy_minutes = isolated_cwd / "artifacts" / "meeting_minutes" / "legacy.minutes.md"
    legacy_minutes.write_text("# Legacy\nNo evidence json.", encoding="utf-8")
    err_no_sidecar = mcp_server.get_meeting_evidence("legacy.minutes.md")
    assert err_no_sidecar.startswith("Error:")
    assert "legacy.evidence.json" in err_no_sidecar

    # Missing external transcript file emits transcript_warning instead of crashing
    missing_tx_minutes = isolated_cwd / "artifacts" / "meeting_minutes" / "orphan.minutes.md"
    missing_tx_minutes.write_text("# Orphan\nNotes.", encoding="utf-8")
    missing_tx_ev = isolated_cwd / "artifacts" / "meeting_minutes" / "orphan.evidence.json"
    missing_tx_ev.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_type": "recording",
                "source_filename": "orphan.mp4",
                "minutes_file": "orphan.minutes.md",
                "transcript_path": str(tmp_path / "deleted.transcript.txt"),
                "transcript_text": None,
                "screenshots_dir": None,
                "screenshots": [],
                "notes_style": "Executive Summary",
                "output_language": "English",
                "generated_at": "2026-12-07T00:00:00",
            }
        ),
        encoding="utf-8",
    )
    orphan_res = json.loads(mcp_server.get_meeting_evidence("orphan.minutes.md"))
    assert orphan_res["transcript_text"] is None
    assert "transcript_warning" in orphan_res

    # Invalid JSON in evidence file returns Error
    bad_minutes = isolated_cwd / "artifacts" / "meeting_minutes" / "bad.minutes.md"
    bad_minutes.write_text("# Bad\nNotes.", encoding="utf-8")
    bad_ev = isolated_cwd / "artifacts" / "meeting_minutes" / "bad.evidence.json"
    bad_ev.write_text("{not valid json", encoding="utf-8")
    assert mcp_server.get_meeting_evidence("bad.minutes.md").startswith("Error:")


def test_mcp_get_meeting_evidence_empty_workspace_returns_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MEETING_NOTES_DATA_DIR", raising=False)
    res = mcp_server.get_meeting_evidence()
    assert res.startswith("Error:")


def test_mcp_recommend_capture_settings_real_video_and_errors(monkeypatch, synthetic_video, tmp_path):
    _wire_mcp_pipeline(monkeypatch)

    res_raw = mcp_server.recommend_capture_settings(str(synthetic_video))
    data = json.loads(res_raw)
    assert data["filename"] == synthetic_video.name
    assert data["duration_seconds"] > 0
    assert data["interval_seconds"] >= 10
    assert data["max_frames"] >= 1
    assert data["max_screenshots"] == data["max_frames"]
    assert data["estimated_request_bytes"] <= data["budget_bytes"]
    assert "Recording" in data["payload_budget_guidance"]
    assert "Screenshots" in data["payload_budget_guidance"]

    assert mcp_server.recommend_capture_settings("").startswith("Error:")
    assert mcp_server.recommend_capture_settings(str(tmp_path / "missing.mp4")).startswith("Error:")
    assert mcp_server.recommend_capture_settings(str(tmp_path)).startswith("Error:")

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a real video")
    assert mcp_server.recommend_capture_settings(str(corrupt)).startswith("Error:")


def test_mcp_backward_compatible_tools_resources_and_glossary_terminology():
    expected_existing_tools = {
        "test_llm_connection",
        "generate_meeting_notes",
        "list_meeting_minutes",
        "get_meeting_minutes",
        "get_latest_meeting_minutes",
        "list_note_styles",
        "get_video_info",
        "prepare_obsidian_export",
        "export_to_obsidian",
    }
    registered_tools = set(mcp_server.mcp._tool_manager._tools.keys())
    assert expected_existing_tools.issubset(registered_tools)
    assert "get_meeting_evidence" in registered_tools
    assert "recommend_capture_settings" in registered_tools

    registered_resources = set(mcp_server.mcp._resource_manager._resources.keys())
    assert {
        "meeting-notes://minutes/latest",
        "meeting-notes://minutes/list",
        "meeting-notes://config/status",
    }.issubset(registered_resources)

    for fn in (mcp_server.get_meeting_evidence, mcp_server.recommend_capture_settings):
        doc = (fn.__doc__ or "").lower()
        for forbidden in ("video", "chatbot", "captions", "template", "summary", "report"):
            assert forbidden not in doc, f"Forbidden GLOSSARY term {forbidden!r} in {fn.__name__}"
