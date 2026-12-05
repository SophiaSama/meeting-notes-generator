"""Seam tests for Meeting Q&A Chatbot (Ticket 01: Meeting Context Capture & Single-Turn Grounded Q&A)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
import uuid

import gradio as gr
import pytest
from fastapi.testclient import TestClient

from meeting_notes.pipeline import (
    MeetingContext,
    PipelineRunResult,
    PipelineService,
    QABudgetReport,
    QAReplyResult,
)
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


@pytest.mark.e2e
def test_run_pipeline_captures_serializable_meeting_context_and_preserves_4_tuple(
    monkeypatch, pipeline, synthetic_video
):
    monkeypatch.setenv("LLM_OCR_MODEL", "mistral-document-ai-2505")
    notes_reply = pipeline.llm_service.reply

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        prompt = (kwargs.get("system_prompt") or "").lower()
        if "ocr extraction assistant" in prompt:
            return "Slide 3: Q4 budget capped at $1.2M"
        return notes_reply

    pipeline.llm_service.call_llm = fake_call_llm

    result = pipeline.run_pipeline(
        str(synthetic_video),
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
        interval_seconds=2,
        max_frames=8,
        notes_style="Executive Summary",
        output_language="English",
    )

    # 1. Existing 4-tuple unpacking continues to work unchanged.
    assert isinstance(result, PipelineRunResult)
    thumbnails, notes_text, html_notes, out_path = result
    assert len(thumbnails) == 2
    assert "Executive Summary" in notes_text
    assert html_notes.startswith("<!DOCTYPE html>")
    assert Path(out_path).exists()

    # 2. MeetingContext is attached and also retrievable via return_context=True.
    ctx = result.meeting_context
    assert isinstance(ctx, MeetingContext)
    assert isinstance(ctx, dict)

    # Must be 100% JSON-serializable (no raw PIL Image or base64 blobs).
    serialized = json.dumps(ctx)
    assert "base64_jpeg" not in serialized
    assert "pil_image" not in serialized

    assert ctx["info"]["filename"].startswith("team_sync_")
    assert ctx["output_language"] == "English"
    assert ctx["notes_style"] == "Executive Summary"
    assert ctx["model"] == PROXY_ARGS["model"]
    assert ctx["source_signature"] == PipelineService.compute_source_signature(
        video_file=str(synthetic_video)
    )
    assert ctx["transcript_source_label"] == "transcript"
    assert "welcome to the test meeting" in ctx["transcript_evidence"].lower()
    assert "The team agreed to ship the meeting-notes pipeline." in ctx["markdown_notes"]

    frames_meta = ctx["frames_metadata"]
    assert len(frames_meta) == 2
    assert frames_meta[0]["index"] == 1
    assert frames_meta[0]["time_str"] == "0:02"
    assert "Q4 budget capped at $1.2M" in frames_meta[0]["ocr_text"]
    assert "budget" in frames_meta[0]["ocr_keywords"]
    assert "pil_image" not in frames_meta[0]
    assert "base64_jpeg" not in frames_meta[0]


@pytest.mark.e2e
def test_generate_then_query_video_flow_grounds_on_notes_transcript_and_ocr(
    monkeypatch, pipeline, synthetic_video
):
    monkeypatch.setenv("LLM_OCR_MODEL", "mistral-document-ai-2505")
    notes_reply = pipeline.llm_service.reply

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        prompt = (kwargs.get("system_prompt") or "").lower()
        if "ocr extraction assistant" in prompt:
            return "Latency target: 42ms p99"
        if kwargs.get("stage") == "meeting_qa":
            return "According to Screenshot 1 at 0:02, the latency target is 42ms p99, and Alice owns the export format."
        return notes_reply

    pipeline.llm_service.call_llm = fake_call_llm

    _, _, _, _, meeting_context = pipeline.run_pipeline(
        str(synthetic_video),
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
        interval_seconds=2,
        max_frames=8,
        notes_style="Executive Summary",
        output_language="Spanish",
        return_context=True,
    )

    reply, updated_history = pipeline.query_meeting(
        "What was the latency target on the slide and who owns the export format?",
        [],
        meeting_context,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )

    assert "42ms p99" in reply
    assert "Screenshot 1 at 0:02" in reply
    assert updated_history == [
        {
            "role": "user",
            "content": "What was the latency target on the slide and who owns the export format?",
        },
        {
            "role": "assistant",
            "content": "According to Screenshot 1 at 0:02, the latency target is 42ms p99, and Alice owns the export format.",
        },
    ]

    qa_call = pipeline.llm_service.calls[-1]
    assert qa_call["kwargs"]["stage"] == "meeting_qa"
    qa_system_prompt = qa_call["kwargs"]["system_prompt"]
    assert "Spanish" in qa_system_prompt
    assert "not mentioned" in qa_system_prompt.lower()
    assert "chain-of-thought" in qa_system_prompt.lower()

    qa_prompt_blob = _all_messages_text(qa_call["messages"])
    assert "Current question:" not in qa_call["messages"][0]["content"]
    assert "welcome to the test meeting" in qa_prompt_blob.lower()
    assert "finalize the export format" in qa_prompt_blob
    assert "[Screenshot 1 at 0:02]" in qa_prompt_blob
    assert "Latency target: 42ms p99" in qa_prompt_blob
    assert "What was the latency target on the slide and who owns the export format?" in qa_prompt_blob


@pytest.mark.e2e
def test_generate_then_query_transcript_only_flow(pipeline, tmp_path):
    transcript_path = tmp_path / "standup.transcript.txt"
    transcript_path.write_text(
        "[00:03:15] Bob: We are postponing the database migration to next Tuesday due to schema lock risks.",
        encoding="utf-8",
    )

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        if kwargs.get("stage") == "meeting_qa":
            return "At [00:03:15], Bob stated the database migration is postponed to next Tuesday due to schema lock risks."
        return "## Executive Summary\nDatabase migration discussed."

    pipeline.llm_service.call_llm = fake_call_llm

    _, _, _, _, meeting_context = pipeline.run_pipeline_with_context(
        None,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
        interval_seconds=30,
        max_frames=8,
        notes_style="Detailed Notes",
        output_language="English",
        transcript_file=str(transcript_path),
    )

    assert meeting_context["frames_metadata"] == []
    assert "postponing the database migration" in meeting_context["transcript_evidence"]

    reply, updated_history = pipeline.query_meeting_safe(
        "Why did Bob postpone the database migration?",
        [],
        meeting_context,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
        output_language="French",
    )

    assert "schema lock risks" in reply
    assert len(updated_history) == 2
    qa_call = pipeline.llm_service.calls[-1]
    assert "French" in qa_call["kwargs"]["system_prompt"]
    qa_blob = _all_messages_text(qa_call["messages"])
    assert "No screenshots captured (transcript-only mode)." in qa_blob
    assert "postponing the database migration to next Tuesday" in qa_blob


@pytest.mark.parametrize("missing_ctx", [None, {}, {"markdown_notes": "   ", "transcript_evidence": ""}])
def test_missing_context_guardrail_does_not_call_llm(pipeline, missing_ctx):
    with pytest.raises(gr.Error, match="generate meeting notes first"):
        pipeline.query_meeting(
            "What were the action items?",
            [],
            missing_ctx,
            PROXY_ARGS["base_url"],
            PROXY_ARGS["api_key"],
            PROXY_ARGS["model"],
        )

    assert pipeline.llm_service.calls == []

    reply, history = pipeline.query_meeting_safe(
        "What were the action items?",
        [],
        missing_ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    assert "generate meeting notes first" in reply.lower()
    assert len(history) == 2
    assert history[-1]["role"] == "assistant"
    assert "generate meeting notes first" in history[-1]["content"].lower()
    assert pipeline.llm_service.calls == []


@pytest.mark.parametrize("blank_question", ["", "   ", "\n\t  "])
def test_empty_question_guardrail_leaves_history_unchanged_without_calling_llm(
    pipeline, blank_question
):
    meeting_context = PipelineService.build_meeting_context(
        info={"filename": "sync.mp4", "duration_str": "1:00", "resolution": "1280x720"},
        markdown_notes="## Summary\nShipped.",
        transcript_evidence="Hello everyone.",
        transcript_source_label="transcript",
        frames=[],
        output_language="English",
        notes_style="Executive Summary",
    )
    prior_history = [
        {"role": "user", "content": "Who attended?"},
        {"role": "assistant", "content": "Alice and Bob."},
    ]

    reply, updated_history = pipeline.query_meeting(
        blank_question,
        prior_history,
        meeting_context,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    assert reply == ""
    assert updated_history == prior_history
    assert pipeline.llm_service.calls == []

    safe_reply, safe_history = pipeline.query_meeting_safe(
        blank_question,
        prior_history,
        meeting_context,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    assert safe_reply == ""
    assert safe_history == prior_history
    assert pipeline.llm_service.calls == []


def test_qa_budget_report_defaults_and_immutability():
    report = QABudgetReport()
    assert report.budget_limit_reached is False
    assert report.trimmed_sections == ()
    assert report.is_condensed_digest is False
    assert report.estimated_input_tokens == 0
    assert report.reserved_completion_tokens == 0
    assert report.usable_window_tokens == 0
    assert report.context_window_tokens == 0

    with pytest.raises(FrozenInstanceError):
        report.budget_limit_reached = True  # type: ignore[misc]


def test_qa_reply_result_unpacking_and_method_return_types(pipeline):
    report = QABudgetReport(
        budget_limit_reached=True,
        trimmed_sections=("markdown_notes",),
        estimated_input_tokens=500,
        reserved_completion_tokens=200,
        usable_window_tokens=900,
        context_window_tokens=1000,
    )
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    wrapped = QAReplyResult(("Hello", history), budget_report=report)

    assert isinstance(wrapped, tuple)
    reply, unpacked_history = wrapped
    assert reply == "Hello"
    assert unpacked_history == history
    assert wrapped == ("Hello", history)
    assert wrapped.budget_report is report

    meeting_context = PipelineService.build_meeting_context(
        info={"filename": "sync.mp4", "duration_str": "1:00", "resolution": "1280x720"},
        markdown_notes="## Summary\nShipped.",
        transcript_evidence="Hello everyone.",
        transcript_source_label="transcript",
        frames=[],
        output_language="English",
        notes_style="Executive Summary",
    )
    res = pipeline.query_meeting(
        "What shipped?",
        [],
        meeting_context,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    assert isinstance(res, QAReplyResult)
    r_text, r_hist = res
    assert isinstance(r_text, str)
    assert len(r_hist) == 2
    assert isinstance(res.budget_report, QABudgetReport)
    assert res.budget_report.context_window_tokens == 128_000

    safe_res = pipeline.query_meeting_safe(
        "What shipped?",
        [],
        meeting_context,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    assert isinstance(safe_res, QAReplyResult)
    s_text, s_hist = safe_res
    assert isinstance(s_text, str)
    assert len(s_hist) == 2
    assert isinstance(safe_res.budget_report, QABudgetReport)


def test_max_note_versions_env_parsing_and_clamping(monkeypatch):
    monkeypatch.delenv("LLM_QA_MAX_NOTE_VERSIONS", raising=False)
    assert PipelineService.max_note_versions() == 3

    monkeypatch.setenv("LLM_QA_MAX_NOTE_VERSIONS", "5")
    assert PipelineService.max_note_versions() == 5

    monkeypatch.setenv("LLM_QA_MAX_NOTE_VERSIONS", "0")
    assert PipelineService.max_note_versions() == 1

    monkeypatch.setenv("LLM_QA_MAX_NOTE_VERSIONS", "-4")
    assert PipelineService.max_note_versions() == 1

    monkeypatch.setenv("LLM_QA_MAX_NOTE_VERSIONS", "not-a-number")
    assert PipelineService.max_note_versions() == 3


def test_compute_source_signature_precedence_and_edge_cases(tmp_path):
    video_bytes = b"\x00\x01\x02video-payload"
    tx_bytes = b"[00:00:01] Alice: Hello\n"
    video_path = tmp_path / "meeting.mp4"
    tx_path = tmp_path / "meeting.txt"
    video_path.write_bytes(video_bytes)
    tx_path.write_bytes(tx_bytes)

    expected_video_sig = hashlib.sha256(video_bytes).hexdigest()
    expected_tx_sig = hashlib.sha256(tx_bytes).hexdigest()

    # Video takes precedence over transcript_file and transcript_text.
    assert (
        PipelineService.compute_source_signature(
            video_file=str(video_path),
            transcript_file=str(tx_path),
            transcript_text="ignored",
        )
        == expected_video_sig
    )
    assert (
        PipelineService.compute_source_signature(video_file={"path": str(video_path)})
        == expected_video_sig
    )
    assert (
        PipelineService.compute_source_signature(video_file=SimpleNamespace(name=str(video_path)))
        == expected_video_sig
    )

    # Transcript file formats (str, Path, Gradio dict, .name object)
    assert PipelineService.compute_source_signature(transcript_file=tx_path) == expected_tx_sig
    assert (
        PipelineService.compute_source_signature(transcript_file={"name": str(tx_path)})
        == expected_tx_sig
    )
    assert (
        PipelineService.compute_source_signature(
            transcript_file=SimpleNamespace(name=str(tx_path))
        )
        == expected_tx_sig
    )

    # Transcript text fallback
    assert PipelineService.compute_source_signature(
        transcript_text="hello world"
    ) == hashlib.sha256(b"hello world").hexdigest()

    # Missing/unreadable inputs return empty string cleanly
    assert PipelineService.compute_source_signature() == ""
    assert (
        PipelineService.compute_source_signature(
            video_file=str(tmp_path / "missing.mp4"),
            transcript_file=str(tx_path),
        )
        == ""
    )
    assert PipelineService.compute_source_signature(transcript_file=object()) == ""


def test_format_qa_budget_status_canonical_terms():
    forbidden = ("minutes", "video", "frame", "chatbot")

    ready = PipelineService.format_qa_budget_status(None, version_label="v1 · Executive Summary")
    assert "v1 · Executive Summary" in ready
    assert "Meeting Chat ready" in ready
    for term in forbidden:
        assert term not in ready.lower()

    trimmed_report = QABudgetReport(
        budget_limit_reached=True,
        trimmed_sections=("chat_history", "markdown_notes"),
        is_condensed_digest=True,
        estimated_input_tokens=11500,
        reserved_completion_tokens=4000,
        usable_window_tokens=14400,
        context_window_tokens=16000,
    )
    warn = PipelineService.format_qa_budget_status(trimmed_report)
    assert "Meeting Notes" in warn
    assert "earlier Meeting Chat turns" in warn
    assert "11,500" in warn
    assert "14,400" in warn
    assert "condensed Transcript digest" in warn
    for term in forbidden:
        assert term not in warn.lower()

    digest_report = QABudgetReport(
        budget_limit_reached=False,
        is_condensed_digest=True,
        estimated_input_tokens=3000,
        reserved_completion_tokens=4000,
        usable_window_tokens=115200,
        context_window_tokens=128000,
    )
    digest_status = PipelineService.format_qa_budget_status(digest_report)
    assert "condensed Transcript digest" in digest_status
    for term in forbidden:
        assert term not in digest_status.lower()


def test_build_meeting_context_version_defaults_and_overrides():
    ctx_default = PipelineService.build_meeting_context(
        info={"filename": "sync.mp4", "duration_str": "1:00", "resolution": "1280x720"},
        markdown_notes="## Summary\nShipped.",
        transcript_evidence="Hello everyone.",
        transcript_source_label="transcript",
        frames=[],
        output_language="English",
        notes_style="Executive Summary",
    )
    # Valid UUID generation_id
    parsed_uuid = uuid.UUID(ctx_default["generation_id"])
    assert str(parsed_uuid) == ctx_default["generation_id"]
    assert ctx_default["version_number"] == 1
    assert re.match(r"^\d{2}:\d{2}:\d{2}$", ctx_default["created_at"])
    assert ctx_default["model"] == ""
    assert ctx_default["source_signature"] == ""
    assert ctx_default["is_condensed_digest"] is False
    assert ctx_default["version_label"] == (
        f"v1 · Executive Summary · English · default · {ctx_default['created_at']}"
    )
    assert json.dumps(ctx_default)

    ctx_custom = PipelineService.build_meeting_context(
        info={"filename": "long.mp4", "duration_str": "60:00", "resolution": "1920x1080"},
        markdown_notes="## Notes\nDetailed.",
        transcript_evidence="Digest content",
        transcript_source_label="condensed transcript digest generated from all transcript segments",
        frames=[],
        output_language="Spanish",
        notes_style="Detailed Notes",
        model="gpt-4o",
        generation_id="gen-123",
        version_number=3,
        created_at="14:05:09",
        source_signature="deadbeef",
    )
    assert ctx_custom["generation_id"] == "gen-123"
    assert ctx_custom["version_number"] == 3
    assert ctx_custom["created_at"] == "14:05:09"
    assert ctx_custom["model"] == "gpt-4o"
    assert ctx_custom["source_signature"] == "deadbeef"
    assert ctx_custom["is_condensed_digest"] is True
    assert ctx_custom["version_label"] == "v3 · Detailed Notes · Spanish · gpt-4o · 14:05:09"


def test_build_qa_grounding_message_omits_duplicate_question_and_trimmed_sections():
    ctx = PipelineService.build_meeting_context(
        info={"filename": "sync.mp4", "duration_str": "2:00", "resolution": "1280x720"},
        markdown_notes="## Summary\nAction item.",
        transcript_evidence="[00:00:10] Alice: Ship it.",
        transcript_source_label="transcript",
        frames=[
            {
                "time_str": "0:15",
                "ocr_text": "Release Checklist",
                "ocr_keywords": ["release", "checklist"],
            }
        ],
        output_language="English",
        notes_style="Executive Summary",
    )

    full = PipelineService._build_qa_grounding_message(ctx, question="Ignored duplicate?")
    assert "Current question:" not in full
    assert "Generated Meeting Minutes:" in full
    assert "OCR text hint: Release Checklist" in full
    assert "(keywords: release, checklist)" in full

    no_notes = PipelineService._build_qa_grounding_message(ctx, notes_char_limit=0)
    assert "Generated Meeting Minutes:" not in no_notes
    assert "Transcript Evidence (transcript):" in no_notes

    no_ocr = PipelineService._build_qa_grounding_message(ctx, include_ocr_text=False)
    assert "[Screenshot 1 at 0:15]: Captured frame." in no_ocr
    assert "OCR text hint:" not in no_ocr
    assert "keywords:" not in no_ocr


def test_qa_max_images_per_turn_env_parsing_and_clamping(monkeypatch):
    monkeypatch.delenv("LLM_QA_MAX_IMAGES_PER_TURN", raising=False)
    assert PipelineService._qa_max_images_per_turn() == 4

    monkeypatch.setenv("LLM_QA_MAX_IMAGES_PER_TURN", "6")
    assert PipelineService._qa_max_images_per_turn() == 6

    monkeypatch.setenv("LLM_QA_MAX_IMAGES_PER_TURN", "0")
    assert PipelineService._qa_max_images_per_turn() == 1

    monkeypatch.setenv("LLM_QA_MAX_IMAGES_PER_TURN", "bad")
    assert PipelineService._qa_max_images_per_turn() == 4


def test_load_and_encode_qa_image_normalization_resize_tile_tokens_and_errors(tmp_path):
    import base64
    import io
    import math
    from PIL import Image

    # 1. Oversized RGBA PNG with transparent border -> white RGB composite + <=1568px JPEG
    rgba_path = tmp_path / "annotated.png"
    rgba = Image.new("RGBA", (3136, 1568), (0, 0, 0, 0))
    for x in range(100, 200):
        for y in range(100, 200):
            rgba.putpixel((x, y), (255, 0, 0, 255))
    rgba.save(rgba_path, format="PNG")

    data_url, tile_tokens = PipelineService._load_and_encode_qa_image({"file": {"path": str(rgba_path)}})
    assert data_url.startswith("data:image/jpeg;base64,")
    raw_bytes = base64.b64decode(data_url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw_bytes)) as encoded_img:
        assert encoded_img.format == "JPEG"
        assert encoded_img.mode == "RGB"
        assert max(encoded_img.size) == 1568
        assert encoded_img.size == (1568, 784)
        # Top-left corner was transparent -> composited onto white background
        assert encoded_img.getpixel((0, 0))[0] > 240
        assert encoded_img.getpixel((0, 0))[1] > 240
        assert encoded_img.getpixel((0, 0))[2] > 240
    expected_tokens = 85 + 170 * math.ceil(1568 / 512) * math.ceil(784 / 512)
    assert tile_tokens == expected_tokens

    # 2. EXIF orientation=6 (90 deg CW rotation -> 600x400 becomes 400x600)
    exif_path = tmp_path / "rotated.jpg"
    rect = Image.new("RGB", (600, 400), (10, 20, 30))
    exif = rect.getexif()
    exif[274] = 6  # Orientation: Rotate 270 CW / 90 CCW stored -> transpose to 400x600
    rect.save(exif_path, format="JPEG", exif=exif)
    rot_url, rot_tokens = PipelineService._load_and_encode_qa_image(exif_path)
    with Image.open(io.BytesIO(base64.b64decode(rot_url.split(",", 1)[1]))) as rot_img:
        assert rot_img.size == (400, 600)
    assert rot_tokens == 85 + 170 * 1 * 2

    # 3. Missing and corrupt images raise gr.Error mentioning Chat Attachment
    with pytest.raises(gr.Error, match="Chat Attachment"):
        PipelineService._load_and_encode_qa_image(str(tmp_path / "does_not_exist.png"))

    corrupt_path = tmp_path / "broken.png"
    corrupt_path.write_bytes(b"not-an-image")
    with pytest.raises(gr.Error, match="Chat Attachment"):
        PipelineService._load_and_encode_qa_image({"path": str(corrupt_path)})


def test_query_meeting_accepts_image_only_turn_and_stores_gradio_chatbot_format(pipeline, tmp_path):
    from PIL import Image

    img_path = tmp_path / "sketch.png"
    Image.new("RGB", (320, 240), (20, 120, 220)).save(img_path, format="PNG")

    ctx = PipelineService.build_meeting_context(
        info={"filename": "sync.mp4", "duration_str": "1:00", "resolution": "1280x720"},
        markdown_notes="## Summary\nReviewed architecture diagram.",
        transcript_evidence="[00:00:10] Alice: Check the highlighted box.",
        transcript_source_label="transcript",
        frames=[],
        output_language="English",
        notes_style="Executive Summary",
    )

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        return "The highlighted box shows the API gateway."

    pipeline.llm_service.call_llm = fake_call_llm

    reply, updated_history = pipeline.query_meeting(
        "   ",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
        attachments=[{"path": str(img_path)}],
    )
    assert "API gateway" in reply
    assert updated_history == [
        {"role": "user", "content": [{"path": str(img_path)}]},
        {"role": "assistant", "content": reply},
    ]
    # Gradio 6.15.2 gr.Chatbot must accept the stored history without ValueError
    postprocessed = gr.Chatbot().postprocess(updated_history)
    assert len(postprocessed.root) == 2

    sent_user_content = pipeline.llm_service.calls[-1]["messages"][-1]["content"]
    assert isinstance(sent_user_content, list)
    assert len(sent_user_content) == 1
    assert sent_user_content[0]["type"] == "image_url"
    assert sent_user_content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_query_meeting_rejects_excess_chat_attachments(pipeline, tmp_path):
    from PIL import Image

    paths = []
    for i in range(5):
        p = tmp_path / f"img_{i}.png"
        Image.new("RGB", (64, 64), (i * 40, 50, 100)).save(p, format="PNG")
        paths.append(str(p))

    ctx = PipelineService.build_meeting_context(
        info={"filename": "sync.mp4", "duration_str": "1:00", "resolution": "1280x720"},
        markdown_notes="## Summary\nShipped.",
        transcript_evidence="[00:00:10] Alice: Ready.",
        transcript_source_label="transcript",
        frames=[],
        output_language="English",
        notes_style="Executive Summary",
    )

    with pytest.raises(gr.Error, match="Chat Attachment"):
        pipeline.query_meeting(
            "Compare all five",
            [],
            ctx,
            PROXY_ARGS["base_url"],
            PROXY_ARGS["api_key"],
            PROXY_ARGS["model"],
            attachments=paths,
        )
    assert pipeline.llm_service.calls == []

    safe_reply, safe_hist = pipeline.query_meeting_safe(
        "Compare all five",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
        attachments=paths,
    )
    assert "Chat Attachment" in safe_reply
    assert len(safe_hist) == 2
    assert safe_hist[-1]["role"] == "assistant"
    assert pipeline.llm_service.calls == []


def test_web_ui_wiring_serves_chat_controls_and_endpoints(pipeline):
    client = TestClient(create_web_app(pipeline_service=pipeline))
    page = client.get("/")
    assert page.status_code == 200
    for marker in (
        "Meeting Chat",
        "Notes Version",
        "notes-version-select",
        "chat-attach-btn",
        "chat-input",
        "send-chat-btn",
        "clear-chat-btn",
    ):
        assert marker in page.text

    sid = client.post("/api/sessions").json()["session_id"]
    resp = client.post(
        f"/api/sessions/{sid}/chat",
        json={"question": "What were the action items?", **PROXY_ARGS},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert "generate meeting notes first" in payload["reply"].lower()
    assert len(payload["history"]) == 2

    cleared = client.delete(f"/api/sessions/{sid}/chat")
    assert cleared.status_code == 200
    assert cleared.json()["history"] == []
