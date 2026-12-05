"""Seam and lifecycle tests for Meeting Chat via FastAPI web session endpoints."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from meeting_notes.pipeline import PipelineService
from meeting_notes.web import create_web_app

PROXY_ARGS = dict(
    base_url="http://localhost:4000",
    api_key="test-key",
    model="gpt-4o",
)


def _content_text_blob(content) -> str:
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return str(content)


def _all_messages_text(messages: list[dict]) -> str:
    return "\n".join(_content_text_blob(m.get("content", "")) for m in messages)


def _parse_sse_events(client: TestClient, session_id: str, job_id: str) -> list[tuple[str, dict[str, Any]]]:
    raw = client.get(f"/api/sessions/{session_id}/jobs/{job_id}/events").text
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


def _upload_and_generate(
    client: TestClient,
    session_id: str,
    file_path: Path,
    *,
    interval_seconds: int = 30,
    max_frames: int = 8,
    notes_style: str = "Executive Summary",
    output_language: str = "English",
) -> list[tuple[str, dict[str, Any]]]:
    with file_path.open("rb") as fh:
        up = client.post(
            f"/api/sessions/{session_id}/upload",
            files={"file": (file_path.name, fh, "application/octet-stream")},
            data={"kind": "auto"},
        )
    assert up.status_code == 200
    gen = client.post(
        f"/api/sessions/{session_id}/generate",
        json={
            **PROXY_ARGS,
            "interval_seconds": interval_seconds,
            "max_frames": max_frames,
            "notes_style": notes_style,
            "output_language": output_language,
        },
    )
    assert gen.status_code == 202
    return _parse_sse_events(client, session_id, gen.json()["job_id"])


@pytest.mark.e2e
def test_consecutive_generations_replace_context_and_clear_chat_with_zero_bleed(
    pipeline: PipelineService, tmp_path: Path
):
    """Generating Meeting A then Meeting B replaces context, clears chat history, and prevents bleed."""
    client = TestClient(create_web_app(pipeline_service=pipeline))
    sid = client.post("/api/sessions").json()["session_id"]

    transcript_a = tmp_path / "meeting_alpha.transcript.txt"
    transcript_a.write_text(
        "[00:01:00] Alice: Project Phoenix launch date is October 14 with budget $500k.",
        encoding="utf-8",
    )
    transcript_b = tmp_path / "meeting_beta.transcript.txt"
    transcript_b.write_text(
        "[00:02:30] Carol: Project Nebula freeze is November 22 with budget $900k.",
        encoding="utf-8",
    )

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        blob = _all_messages_text(messages)
        if kwargs.get("stage") == "meeting_qa":
            if "Project Nebula" in blob:
                return "Project Nebula freezes on November 22 with a $900k budget."
            return "Project Phoenix launches on October 14 with a $500k budget."
        if "Project Phoenix" in blob:
            return "## Executive Summary\nAlpha notes: Project Phoenix launches October 14."
        return "## Executive Summary\nBeta notes: Project Nebula freezes November 22."

    pipeline.llm_service.call_llm = fake_call_llm

    events_a = _upload_and_generate(client, sid, transcript_a)
    complete_a = next(data for name, data in events_a if name == "complete")
    assert "Project Phoenix" in complete_a["notes_markdown"]
    assert complete_a["has_screenshots"] is False
    assert len(complete_a["versions"]) == 1
    assert complete_a["active_generation_id"]
    assert complete_a["budget_status"]

    chat_a = client.post(
        f"/api/sessions/{sid}/chat",
        json={"question": "When does Project Phoenix launch?", "output_language": "English", **PROXY_ARGS},
    ).json()
    assert len(chat_a["history"]) == 2
    assert "October 14" in chat_a["reply"]

    events_b = _upload_and_generate(client, sid, transcript_b)
    complete_b = next(data for name, data in events_b if name == "complete")
    assert "Project Nebula" in complete_b["notes_markdown"]
    assert "Project Phoenix" not in complete_b["notes_markdown"]
    assert len(complete_b["versions"]) == 1

    chat_b = client.post(
        f"/api/sessions/{sid}/chat",
        json={"question": "What is the freeze date and budget?", "output_language": "English", **PROXY_ARGS},
    ).json()
    assert len(chat_b["history"]) == 2
    assert "November 22" in chat_b["reply"]

    qa_call_b = pipeline.llm_service.calls[-1]
    assert qa_call_b["kwargs"]["stage"] == "meeting_qa"
    qa_blob_b = _all_messages_text(qa_call_b["messages"])
    assert "Project Nebula" in qa_blob_b
    assert "November 22" in qa_blob_b
    assert "Project Phoenix" not in qa_blob_b
    assert "October 14" not in qa_blob_b
    assert "$500k" not in qa_blob_b


@pytest.mark.e2e
def test_consecutive_video_runs_replace_frame_ocr_and_transcript_context(
    monkeypatch: pytest.MonkeyPatch,
    pipeline: PipelineService,
    synthetic_video: Path,
    tmp_path: Path,
):
    """Running pipeline on two distinct video uploads replaces OCR and transcript context."""
    monkeypatch.setenv("LLM_OCR_MODEL", "mistral-document-ai-2505")
    client = TestClient(create_web_app(pipeline_service=pipeline))
    sid = client.post("/api/sessions").json()["session_id"]

    video_a = tmp_path / "video_alpha.mp4"
    video_a.write_bytes(synthetic_video.read_bytes())
    video_b = tmp_path / "video_beta.mp4"
    video_b.write_bytes(synthetic_video.read_bytes())

    active_video = {"tag": "alpha"}

    def fake_transcribe(video_path, **kwargs):
        video = Path(video_path)
        transcripts_dir = Path.cwd() / "artifacts" / "transcripts"
        transcripts_dir.mkdir(parents=True, exist_ok=True)
        transcript_path = transcripts_dir / f"{video.stem}.transcript.txt"
        transcript_plain_path = transcripts_dir / f"{video.stem}.full.txt"
        manifest_path = transcripts_dir / f"{video.stem}.manifest.json"
        if active_video["tag"] == "alpha":
            text = "[Chunk 1]\nSpeaker Alpha: The Alpha server port is 8081.\n"
        else:
            text = "[Chunk 1]\nSpeaker Beta: The Beta server port is 9092.\n"
        transcript_path.write_text(text, encoding="utf-8")
        transcript_plain_path.write_text(text, encoding="utf-8")
        manifest_path.write_text("{}", encoding="utf-8")
        return {
            "transcript_text": text,
            "transcript_path": str(transcript_path),
            "transcript_plain_path": str(transcript_plain_path),
            "manifest_path": str(manifest_path),
            "manifest": {"coverage_ratio": 1.0, "status": "ok", "actual_chunks": 1},
        }

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        prompt = (kwargs.get("system_prompt") or "").lower()
        if "ocr extraction assistant" in prompt:
            return (
                "Alpha Slide: SLA 99.5%"
                if active_video["tag"] == "alpha"
                else "Beta Slide: SLA 99.99%"
            )
        if kwargs.get("stage") == "meeting_qa":
            return "Beta port is 9092 and SLA is 99.99%."
        return (
            "## Executive Summary\nAlpha video summary.\n@@SCREENSHOT_1@@"
            if active_video["tag"] == "alpha"
            else "## Executive Summary\nBeta video summary.\n@@SCREENSHOT_1@@"
        )

    pipeline.video_service.transcribe_video_chunked = fake_transcribe
    pipeline.llm_service.call_llm = fake_call_llm

    active_video["tag"] = "alpha"
    events_a = _upload_and_generate(client, sid, video_a, interval_seconds=2, max_frames=8)
    assert any(name == "complete" for name, _ in events_a)

    active_video["tag"] = "beta"
    events_b = _upload_and_generate(client, sid, video_b, interval_seconds=2, max_frames=8)
    complete_b = next(data for name, data in events_b if name == "complete")
    assert complete_b["has_screenshots"] is True

    qa = client.post(
        f"/api/sessions/{sid}/chat",
        json={"question": "What is the server port and SLA on the slide?", **PROXY_ARGS},
    ).json()
    assert "9092" in qa["reply"]
    qa_blob = _all_messages_text(pipeline.llm_service.calls[-1]["messages"])
    assert "Beta Slide: SLA 99.99%" in qa_blob
    assert "Beta server port is 9092" in qa_blob
    assert "Alpha Slide" not in qa_blob
    assert "8081" not in qa_blob


@pytest.mark.e2e
def test_clear_chat_resets_only_conversation_while_preserving_context_and_export(
    pipeline: PipelineService, tmp_path: Path
):
    """Clearing chat resets history while keeping Meeting Notes, Export, and context usable."""
    client = TestClient(create_web_app(pipeline_service=pipeline))
    sid = client.post("/api/sessions").json()["session_id"]

    transcript_path = tmp_path / "design_review.transcript.txt"
    transcript_path.write_text(
        "[00:04:10] Dana: We selected PostgreSQL 16 for the billing service.",
        encoding="utf-8",
    )

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        if kwargs.get("stage") == "meeting_qa":
            return f"Grounded answer ({len(messages)} messages in payload): PostgreSQL 16."
        return "## Executive Summary\nSelected PostgreSQL 16 for billing."

    pipeline.llm_service.call_llm = fake_call_llm

    events = _upload_and_generate(client, sid, transcript_path)
    complete = next(data for name, data in events if name == "complete")
    assert "PostgreSQL 16" in complete["notes_markdown"]
    assert complete["has_screenshots"] is False

    turn1 = client.post(
        f"/api/sessions/{sid}/chat",
        json={"question": "Why did we discuss databases?", "output_language": "English", **PROXY_ARGS},
    ).json()
    assert len(turn1["history"]) == 2
    assert turn1["starter_visible"] is False

    cleared = client.delete(f"/api/sessions/{sid}/chat").json()
    assert cleared["history"] == []
    assert cleared["starter_visible"] is True

    # Export still works after clearing chat
    export_resp = client.get(f"/api/sessions/{sid}/export?theme=ink-wash&mode=dark&download=false")
    assert export_resp.status_code == 200
    assert 'data-art-theme="ink-wash"' in export_resp.text

    # Fresh question receives NO prior conversation turns (2 messages total: context + current question)
    fresh = client.post(
        f"/api/sessions/{sid}/chat",
        json={"question": "Which database version did Dana pick?", "output_language": "English", **PROXY_ARGS},
    ).json()
    assert len(fresh["history"]) == 2
    assert fresh["history"][0]["content"] == "Which database version did Dana pick?"

    last_qa_call = pipeline.llm_service.calls[-1]
    assert len(last_qa_call["messages"]) == 2
    sent_blob = _all_messages_text(last_qa_call["messages"])
    assert "Why did we discuss databases?" not in sent_blob
    assert "PostgreSQL 16" in sent_blob


@pytest.mark.e2e
def test_global_reset_clears_context_and_blocks_subsequent_queries_without_llm_call(
    pipeline: PipelineService, tmp_path: Path
):
    """Resetting the session clears notes, uploads, context, and chat, triggering guardrail."""
    client = TestClient(create_web_app(pipeline_service=pipeline))
    sid = client.post("/api/sessions").json()["session_id"]

    transcript_path = tmp_path / "sprint_retro.transcript.txt"
    transcript_path.write_text(
        "[00:05:00] Eli: Deployment automation reduced rollbacks by 60%.",
        encoding="utf-8",
    )

    events = _upload_and_generate(client, sid, transcript_path)
    assert any(name == "complete" for name, _ in events)

    q1 = client.post(
        f"/api/sessions/{sid}/chat",
        json={"question": "How much did rollbacks drop?", "output_language": "English", **PROXY_ARGS},
    ).json()
    assert len(q1["history"]) == 2
    calls_before_reset = len(pipeline.llm_service.calls)

    reset_resp = client.post(f"/api/sessions/{sid}/reset")
    assert reset_resp.status_code == 200
    assert client.get(f"/api/sessions/{sid}/export").status_code == 404

    post_reset = client.post(
        f"/api/sessions/{sid}/chat",
        json={"question": "What did Eli say?", "output_language": "English", **PROXY_ARGS},
    ).json()
    assert len(post_reset["history"]) == 2
    assert "generate meeting notes first" in post_reset["reply"].lower()
    assert len(pipeline.llm_service.calls) == calls_before_reset


@pytest.mark.e2e
def test_failed_subsequent_generation_clears_stale_meeting_context_and_chat_history(
    pipeline: PipelineService, tmp_path: Path
):
    """If Meeting A succeeds and Meeting B fails, stale Meeting A context and chat are wiped."""
    client = TestClient(create_web_app(pipeline_service=pipeline))
    sid = client.post("/api/sessions").json()["session_id"]

    transcript_a = tmp_path / "meeting_one.transcript.txt"
    transcript_a.write_text("[00:01:00] Frank: Secret codename is AURORA.", encoding="utf-8")
    transcript_b = tmp_path / "meeting_two.transcript.txt"
    transcript_b.write_text("[00:01:00] Grace: Second meeting content.", encoding="utf-8")

    events_a = _upload_and_generate(client, sid, transcript_a)
    assert any(name == "complete" for name, _ in events_a)

    q_a = client.post(
        f"/api/sessions/{sid}/chat",
        json={"question": "What is the codename?", **PROXY_ARGS},
    ).json()
    assert len(q_a["history"]) == 2

    def failing_llm(*args, **kwargs):
        raise RuntimeError("upstream gateway timeout")

    pipeline.llm_service.call_llm = failing_llm

    events_b = _upload_and_generate(client, sid, transcript_b)
    err = next(data for name, data in events_b if name == "error")
    assert "upstream gateway timeout" in err["cause"]
    assert err["preserve_results"] is False
    assert client.get(f"/api/sessions/{sid}/export").status_code == 404

    guardrail = client.post(
        f"/api/sessions/{sid}/chat",
        json={"question": "What is the codename?", **PROXY_ARGS},
    ).json()
    assert len(guardrail["history"]) == 2
    assert "generate meeting notes first" in guardrail["reply"].lower()


def test_concurrent_sessions_are_isolated_and_hold_no_instance_state(
    pipeline: PipelineService, tmp_path: Path
):
    """Two independent browser sessions querying concurrently do not bleed context or history."""
    app = create_web_app(pipeline_service=pipeline)
    client_1 = TestClient(app)
    client_2 = TestClient(app)

    sid_1 = client_1.post("/api/sessions").json()["session_id"]
    sid_2 = client_2.post("/api/sessions").json()["session_id"]

    t1 = tmp_path / "session1.transcript.txt"
    t1.write_text("[00:01:00] Alice: Feature Red is our top Q1 priority.", encoding="utf-8")
    t2 = tmp_path / "session2.transcript.txt"
    t2.write_text("[00:02:00] Bob: Vendor Blue costs $45,000 annually.", encoding="utf-8")

    recorded_payloads: dict[str, dict[str, Any]] = {}

    def fake_call_llm(messages, **kwargs):
        blob = _all_messages_text(messages)
        if kwargs.get("stage") == "meeting_qa":
            if "Feature Red" in blob:
                recorded_payloads["session_1"] = {"messages": messages, "blob": blob}
                return "Session 1 answer: Feature Red KPI is 99.9%."
            if "Vendor Blue" in blob:
                recorded_payloads["session_2"] = {"messages": messages, "blob": blob}
                return "Session 2 answer: Vendor Blue costs $45,000."
            raise AssertionError("Unexpected QA payload")
        if "Feature Red" in blob:
            return "## Summary\nSession 1 agreed to ship Feature Red."
        return "## Summary\nSession 2 approved Vendor Blue contract."

    pipeline.llm_service.call_llm = fake_call_llm

    assert any(name == "complete" for name, _ in _upload_and_generate(client_1, sid_1, t1))
    assert any(name == "complete" for name, _ in _upload_and_generate(client_2, sid_2, t2))

    def _run_1():
        return client_1.post(
            f"/api/sessions/{sid_1}/chat",
            json={
                "question": "What is the KPI for Feature Red?",
                "output_language": "English",
                "reasoning_effort": "low",
                **PROXY_ARGS,
            },
        ).json()

    def _run_2():
        return client_2.post(
            f"/api/sessions/{sid_2}/chat",
            json={
                "question": "How much does Vendor Blue cost?",
                "output_language": "Spanish",
                "reasoning_effort": "high",
                **PROXY_ARGS,
            },
        ).json()

    with ThreadPoolExecutor(max_workers=2) as executor:
        f1 = executor.submit(_run_1)
        f2 = executor.submit(_run_2)
        res_1 = f1.result()
        res_2 = f2.result()

    assert "Feature Red KPI is 99.9%" in res_1["reply"]
    assert "Vendor Blue costs $45,000" in res_2["reply"]

    assert "Feature Red" in recorded_payloads["session_1"]["blob"]
    assert "Vendor Blue" not in recorded_payloads["session_1"]["blob"]
    assert "Vendor Blue" in recorded_payloads["session_2"]["blob"]
    assert "Feature Red" not in recorded_payloads["session_2"]["blob"]

    assert not hasattr(pipeline, "meeting_context")
    assert not hasattr(pipeline, "chat_history")


def test_web_ui_lifecycle_routes_preserve_notes_on_clear_chat_and_reset_all_on_reset(
    pipeline: PipelineService, tmp_path: Path
):
    """Verify Clear Chat leaves notes & export intact while Reset clears everything."""
    client = TestClient(create_web_app(pipeline_service=pipeline))
    sid = client.post("/api/sessions").json()["session_id"]

    t = tmp_path / "weekly.transcript.txt"
    t.write_text("[00:00:10] Sam: Shipped new web workspace.", encoding="utf-8")

    events = _upload_and_generate(client, sid, t)
    assert any(name == "complete" for name, _ in events)

    client.post(f"/api/sessions/{sid}/chat", json={"question": "What shipped?", **PROXY_ARGS})
    assert client.delete(f"/api/sessions/{sid}/chat").json()["history"] == []
    assert client.get(f"/api/sessions/{sid}/export").status_code == 200

    assert client.post(f"/api/sessions/{sid}/reset").status_code == 200
    assert client.get(f"/api/sessions/{sid}/export").status_code == 404


@pytest.mark.e2e
def test_same_meeting_version_selector_eviction_and_parallel_chat_isolation(
    monkeypatch: pytest.MonkeyPatch,
    pipeline: PipelineService,
    tmp_path: Path,
):
    """Regenerating the same Transcript creates monotonic versions (v1..v4) with eviction at cap=3,
    preserves isolated parallel chat histories and budget statuses, respects each version's output_language
    over request language, scopes Clear Chat to the active version, and preserves results on failed regeneration.
    """
    monkeypatch.setenv("LLM_QA_MAX_NOTE_VERSIONS", "3")
    client = TestClient(create_web_app(pipeline_service=pipeline))
    sid = client.post("/api/sessions").json()["session_id"]

    transcript_path = tmp_path / "roadmap_sync.transcript.txt"
    transcript_path.write_text(
        "[00:01:00] Alice: Launch target is May 15.\n[00:02:00] Bob: Security audit completes May 10.",
        encoding="utf-8",
    )

    recorded_system_prompts: list[str] = []

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        if kwargs.get("stage") == "meeting_qa":
            recorded_system_prompts.append(kwargs.get("system_prompt") or "")
            return f"Answer #{len(recorded_system_prompts)}: May 15."
        return f"## Generated Notes #{len(pipeline.llm_service.calls)}\nLaunch target is May 15."

    pipeline.llm_service.call_llm = fake_call_llm

    # v1: Executive Summary / English
    ev1 = _upload_and_generate(
        client,
        sid,
        transcript_path,
        notes_style="Executive Summary",
        output_language="English",
    )
    c1 = next(data for name, data in ev1 if name == "complete")
    v1_id = c1["active_generation_id"]
    assert len(c1["versions"]) == 1
    assert c1["versions"][0]["version_number"] == 1
    assert c1["versions"][0]["version_label"].startswith("v1 · Executive Summary · English · gpt-4o · ")
    assert c1["budget_status"]

    # Ask a question in v1
    q1 = client.post(
        f"/api/sessions/{sid}/chat",
        json={"question": "What is the launch target?", "output_language": "English", **PROXY_ARGS},
    ).json()
    assert len(q1["history"]) == 2
    assert q1["starter_visible"] is False
    assert "v1 · Executive Summary · English" in q1["budget_status"]

    # v2: Action-Oriented / Spanish on the SAME transcript
    ev2 = _upload_and_generate(
        client,
        sid,
        transcript_path,
        notes_style="Action-Oriented",
        output_language="Spanish",
    )
    c2 = next(data for name, data in ev2 if name == "complete")
    v2_id = c2["active_generation_id"]
    assert len(c2["versions"]) == 2
    assert c2["versions"][1]["version_number"] == 2
    assert c2["versions"][1]["version_label"].startswith("v2 · Action-Oriented · Spanish · gpt-4o · ")
    assert c2["chat_history"] == []
    assert c2["notes_markdown"] != c1["notes_markdown"]

    # Ask a question in v2
    q2 = client.post(
        f"/api/sessions/{sid}/chat",
        json={"question": "When does security audit finish?", "output_language": "Spanish", **PROXY_ARGS},
    ).json()
    assert len(q2["history"]) == 2

    # Switch back to v1 -> restores v1 history, hides starter chips
    sel_v1 = client.post(
        f"/api/sessions/{sid}/chat/version",
        json={"generation_id": v1_id},
    )
    assert sel_v1.status_code == 200
    sel_v1_data = sel_v1.json()
    assert sel_v1_data["active_generation_id"] == v1_id
    assert sel_v1_data["history"] == q1["history"]
    assert sel_v1_data["starter_visible"] is False
    assert "v1 · Executive Summary · English" in sel_v1_data["budget_status"]

    # Submit a question on v1 while request sends output_language="Japanese" -> v1's English takes precedence
    q1_t2 = client.post(
        f"/api/sessions/{sid}/chat",
        json={"question": "Repeat the date", "output_language": "Japanese", **PROXY_ARGS},
    ).json()
    assert len(q1_t2["history"]) == 4
    assert "responding in English" in recorded_system_prompts[-1]
    assert "Japanese" not in recorded_system_prompts[-1]

    # Clear Chat on v1 clears ONLY v1; v2's history stays intact
    cleared_v1 = client.delete(f"/api/sessions/{sid}/chat").json()
    assert cleared_v1["history"] == []
    assert cleared_v1["starter_visible"] is True
    assert "Meeting Chat ready" in cleared_v1["budget_status"]

    sel_v2_check = client.post(
        f"/api/sessions/{sid}/chat/version",
        json={"generation_id": v2_id},
    ).json()
    assert sel_v2_check["history"] == q2["history"]

    # Generate v3 and v4 -> cap=3 evicts v1 and retains monotonic v2, v3, v4
    ev3 = _upload_and_generate(
        client,
        sid,
        transcript_path,
        notes_style="Technical Deep-Dive",
        output_language="French",
    )
    c3 = next(data for name, data in ev3 if name == "complete")
    assert [v["version_number"] for v in c3["versions"]] == [1, 2, 3]

    ev4 = _upload_and_generate(
        client,
        sid,
        transcript_path,
        notes_style="Executive Summary",
        output_language="German",
    )
    c4 = next(data for name, data in ev4 if name == "complete")
    assert [v["version_number"] for v in c4["versions"]] == [2, 3, 4]
    assert client.post(
        f"/api/sessions/{sid}/chat/version",
        json={"generation_id": v1_id},
    ).status_code == 404
    sel_v2_still = client.post(
        f"/api/sessions/{sid}/chat/version",
        json={"generation_id": v2_id},
    ).json()
    assert sel_v2_still["history"] == q2["history"]

    # Failed same-source regeneration preserves v2, v3, v4 and prior Meeting Notes
    pipeline.llm_service.call_llm = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("401 Unauthorized")
    )
    ev_fail = _upload_and_generate(
        client,
        sid,
        transcript_path,
        notes_style="Executive Summary",
        output_language="English",
    )
    fail_payload = next(data for name, data in ev_fail if name == "error")
    assert fail_payload["preserve_results"] is True
    assert [v["version_number"] for v in fail_payload["versions"]] == [2, 3, 4]
    assert client.get(f"/api/sessions/{sid}/export").status_code == 200
