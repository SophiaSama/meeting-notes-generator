"""Seam tests for Ticket 02: Multi-Turn Conversation History, Request Budgeting & Reasoning/Output-Limit Resilience."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import meeting_notes.llm as llm_module
from meeting_notes.llm import LLMOutputLimitError, LLMResponse, LLMService
from meeting_notes.notes import NotesService
from meeting_notes.pipeline import (
    MeetingNotesError,
    PipelineService,
    QABudgetReport,
    QAReplyResult,
)
from meeting_notes.video import VideoService

PROXY_ARGS = dict(
    base_url="http://localhost:4000",
    api_key="test-key",
    model="gpt-4o",
)


def _sample_meeting_context(
    *,
    markdown_notes: str = "## Summary\n- Alice owns the API rollout.\n- Bob raised concerns about migration locks.",
    transcript_evidence: str = "[00:01:10] Bob: I am worried about database locks.\n[00:02:30] Alice: We will run it off-hours.",
    transcript_source_label: str = "transcript",
    output_language: str = "English",
):
    return PipelineService.build_meeting_context(
        info={
            "filename": "architecture_sync.mp4",
            "duration": 180.0,
            "duration_str": "3:00",
            "size_mb": "4.50",
            "resolution": "1920x1080",
        },
        markdown_notes=markdown_notes,
        transcript_evidence=transcript_evidence,
        transcript_source_label=transcript_source_label,
        frames=[
            {
                "time_str": "0:45",
                "ocr_text": "Rollout Window: Sunday 02:00 UTC",
                "ocr_keywords": ["rollout", "window", "sunday"],
            }
        ],
        output_language=output_language,
        notes_style="Detailed Notes",
    )


def test_multi_turn_history_preservation_and_input_normalization(pipeline):
    ctx = _sample_meeting_context()
    replies = iter(
        [
            "Bob raised concerns about database locks at [00:01:10].",
            "Alice responded at [00:02:30] that the migration will run off-hours.",
            "Screenshot 1 at 0:45 specifies Sunday 02:00 UTC.",
        ]
    )

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        return next(replies)

    pipeline.llm_service.call_llm = fake_call_llm

    # Turn 1 (empty history)
    r1, h1 = pipeline.query_meeting(
        "What concern did Bob raise?",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    assert "database locks" in r1
    assert len(h1) == 2

    # Turn 2 (pass tuple history format + multimodal list content to verify normalization)
    legacy_and_multimodal_history = [
        ("What concern did Bob raise?", "Bob raised concerns about database locks at [00:01:10]."),
        {
            "role": "user",
            "content": [{"type": "text", "text": "Who replied to him?"}],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Alice replied."}],
        },
    ]
    r2, h2 = pipeline.query_meeting(
        "How did Alice address it?",
        legacy_and_multimodal_history,
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    assert "off-hours" in r2
    assert len(h2) == 6

    # Turn 3 (pass standard dict history from Turn 2)
    r3, h3 = pipeline.query_meeting(
        "What exact window was on the slide?",
        h2,
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    assert "Sunday 02:00 UTC" in r3
    assert len(h3) == 8

    # Verify chronological order in messages sent to LLM on Turn 3
    sent_messages = pipeline.llm_service.calls[-1]["messages"]
    # Index 0 is the grounding message, followed by the 6 prior turn messages, then current question
    assert len(sent_messages) == 8
    assert "Meeting Context" in sent_messages[0]["content"]
    assert sent_messages[1] == {"role": "user", "content": "What concern did Bob raise?"}
    assert sent_messages[2] == {
        "role": "assistant",
        "content": "Bob raised concerns about database locks at [00:01:10].",
    }
    assert sent_messages[3] == {"role": "user", "content": "Who replied to him?"}
    assert sent_messages[4] == {"role": "assistant", "content": "Alice replied."}
    assert sent_messages[5] == {"role": "user", "content": "How did Alice address it?"}
    assert sent_messages[6] == {
        "role": "assistant",
        "content": "Alice responded at [00:02:30] that the migration will run off-hours.",
    }
    assert sent_messages[7] == {
        "role": "user",
        "content": "What exact window was on the slide?",
    }


def test_request_budget_trims_oldest_turns_and_bounds_transcript(monkeypatch, pipeline):
    long_transcript = "TRANSCRIPT_START " + ("Detailed spoken segment. " * 60) + " TRANSCRIPT_END"
    ctx = _sample_meeting_context(transcript_evidence=long_transcript)

    prior_history = [
        {"role": "user", "content": "OLDEST_TURN_Q1: " + ("x" * 1000)},
        {"role": "assistant", "content": "OLDEST_TURN_A1: " + ("y" * 1000)},
        {"role": "user", "content": "MIDDLE_TURN_Q2: " + ("x" * 1000)},
        {"role": "assistant", "content": "MIDDLE_TURN_A2: " + ("y" * 1000)},
        {"role": "user", "content": "RECENT_TURN_Q3: What is the latest status?"},
        {"role": "assistant", "content": "RECENT_TURN_A3: Ready for Sunday rollout."},
    ]

    # Set a tight QnA token window so full history cannot fit without trimming oldest turns
    monkeypatch.setenv("LLM_QA_CONTEXT_WINDOW_TOKENS", "2400")
    monkeypatch.setenv("LLM_QA_SAFETY_RATIO", "0.90")

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        return "Trimmed response ok."

    pipeline.llm_service.call_llm = fake_call_llm

    result = pipeline.query_meeting(
        "Confirm the rollout day?",
        prior_history,
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    assert isinstance(result, QAReplyResult)
    reply, updated_history = result

    assert reply.startswith("Trimmed response ok.")
    assert "_Note:" in reply
    # Returned UI chat history still retains the full conversation + new turn
    assert len(updated_history) == len(prior_history) + 2

    report = result.budget_report
    assert isinstance(report, QABudgetReport)
    assert report.budget_limit_reached is True
    assert "chat_history" in report.trimmed_sections
    available_input = report.usable_window_tokens - report.reserved_completion_tokens
    assert report.estimated_input_tokens <= available_input

    qa_call = pipeline.llm_service.calls[-1]
    sent_messages = qa_call["messages"]
    estimated_tokens = PipelineService._estimate_qa_messages_tokens(
        sent_messages,
        system_prompt=qa_call["kwargs"]["system_prompt"],
    )
    assert estimated_tokens == report.estimated_input_tokens
    assert estimated_tokens <= available_input

    sent_blob = "\n".join(m["content"] for m in sent_messages)
    # Oldest turn was trimmed first to fit budget
    assert "OLDEST_TURN_Q1" not in sent_blob
    assert "OLDEST_TURN_A1" not in sent_blob
    # Grounding context and current question remain intact
    assert "Meeting Context" in sent_messages[0]["content"]
    assert "TRANSCRIPT_START" in sent_messages[0]["content"]
    assert "TRANSCRIPT_END" in sent_messages[0]["content"]
    assert sent_messages[-1] == {"role": "user", "content": "Confirm the rollout day?"}


def test_qa_decoupled_from_notes_byte_and_direct_char_limits(monkeypatch, pipeline):
    long_transcript = (
        "TRANSCRIPT_HEAD " + ("Spoken detail segment. " * 180) + " TRANSCRIPT_TAIL_MARKER"
    )
    assert len(long_transcript) > 3500
    ctx = _sample_meeting_context(transcript_evidence=long_transcript)

    # Tight notes-generation limits must NOT constrain Meeting Chat when token window is ample
    monkeypatch.setenv("LLM_MAX_CHAT_REQUEST_BYTES", "2000")
    monkeypatch.setenv("LLM_DIRECT_TRANSCRIPT_CHAR_LIMIT", "1000")
    monkeypatch.setenv("LLM_QA_CONTEXT_WINDOW_TOKENS", "128000")

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        return "Full transcript ok."

    pipeline.llm_service.call_llm = fake_call_llm

    result = pipeline.query_meeting(
        "What was at the end?",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    reply, _ = result
    assert reply == "Full transcript ok."
    assert result.budget_report is not None
    assert result.budget_report.budget_limit_reached is False
    assert result.budget_report.trimmed_sections == ()

    grounding = pipeline.llm_service.calls[-1]["messages"][0]["content"]
    assert "TRANSCRIPT_TAIL_MARKER" in grounding


@pytest.mark.e2e
def test_map_reduce_condensed_transcript_digest_captured_and_used_in_qa(
    monkeypatch, pipeline, tmp_path
):
    monkeypatch.setenv("LLM_NOTES_MAP_REDUCE_TRIGGER_CHARS", "300")
    monkeypatch.setenv("LLM_NOTES_MAP_REDUCE_SEGMENT_CHARS", "500")

    long_tx_path = tmp_path / "marathon_meeting.txt"
    long_tx_path.write_text(
        "[Chunk 1]\n"
        + ("Alice discussed the Q1 infrastructure budget and Kubernetes node autoscaling. " * 6)
        + "\n[Chunk 2]\n"
        + ("Bob confirmed the security audit passed with zero critical findings on Friday. " * 6),
        encoding="utf-8",
    )

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        stage = kwargs.get("stage")
        if stage == "segment_summary":
            return "### Segment\n- Topics discussed: Autoscaling and security audit."
        if stage == "reduce_summary":
            return "## Condensed Transcript Digest\n- Autoscaling approved.\n- Security audit passed with 0 criticals."
        if stage == "final_notes":
            return "## Executive Summary\nInfrastructure and security reviewed."
        if stage == "meeting_qa":
            return "The security audit had zero critical findings."
        return "ok"

    pipeline.llm_service.call_llm = fake_call_llm

    _, _, _, _, meeting_context = pipeline.run_pipeline_with_context(
        None,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
        interval_seconds=30,
        max_frames=8,
        notes_style="Executive Summary",
        output_language="English",
        transcript_file=str(long_tx_path),
    )

    assert (
        meeting_context["transcript_source_label"]
        == "condensed transcript digest generated from all transcript segments"
    )
    assert "Condensed Transcript Digest" in meeting_context["transcript_evidence"]
    assert "Security audit passed with 0 criticals" in meeting_context["transcript_evidence"]

    reply, _ = pipeline.query_meeting(
        "How many critical findings were in the security audit?",
        [],
        meeting_context,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    assert "zero critical findings" in reply
    qa_messages = pipeline.llm_service.calls[-1]["messages"]
    assert "condensed transcript digest generated from all transcript segments" in qa_messages[0]["content"]
    assert "Security audit passed with 0 criticals" in qa_messages[0]["content"]


def test_dynamic_model_and_reasoning_effort_switching_and_session_isolation(pipeline):
    ctx = _sample_meeting_context()
    observed_efforts: list[tuple[str, str | None, int]] = []

    def fake_call_llm(messages, **kwargs):
        model = kwargs["model"]
        max_tokens = kwargs["max_tokens"]
        effort = LLMService.current_reasoning_effort()
        observed_efforts.append((model, effort, max_tokens))
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs, "effort": effort})
        return f"Answered by {model} (effort={effort})"

    pipeline.llm_service.call_llm = fake_call_llm

    # Turn 1: standard model, effort="low"
    r1, h1 = pipeline.query_meeting(
        "Turn 1 question?",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        "gpt-4o",
        reasoning_effort="low",
    )
    assert r1 == "Answered by gpt-4o (effort=low)"

    # Turn 2: switch to reasoning model "Kimi-K2.6" and effort="high"
    r2, h2 = pipeline.query_meeting(
        "Turn 2 complex question?",
        h1,
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        "Kimi-K2.6",
        reasoning_effort="high",
    )
    assert r2 == "Answered by Kimi-K2.6 (effort=high)"

    assert observed_efforts[0] == ("gpt-4o", "low", PipelineService.DEFAULT_QA_MAX_TOKENS)
    assert observed_efforts[1] == (
        "Kimi-K2.6",
        "high",
        PipelineService.DEFAULT_REASONING_QA_MAX_TOKENS,
    )
    # ContextVar is clean outside the call
    assert LLMService.current_reasoning_effort() is None

    # Verify concurrent session isolation via ThreadPoolExecutor
    def _run_concurrent_turn(effort_val: str) -> str:
        reply, _ = pipeline.query_meeting(
            f"Question with {effort_val}",
            [],
            ctx,
            PROXY_ARGS["base_url"],
            PROXY_ARGS["api_key"],
            "Kimi-K2.6",
            reasoning_effort=effort_val,
        )
        return reply

    with ThreadPoolExecutor(max_workers=4) as pool:
        efforts = ["none", "minimal", "low", "high"]
        results = list(pool.map(_run_concurrent_turn, efforts))

    assert results == [
        "Answered by Kimi-K2.6 (effort=none)",
        "Answered by Kimi-K2.6 (effort=minimal)",
        "Answered by Kimi-K2.6 (effort=low)",
        "Answered by Kimi-K2.6 (effort=high)",
    ]


def test_reasoning_model_output_limit_retry_and_fallback_and_cot_stripping(monkeypatch):
    ctx = _sample_meeting_context()
    fallback_model = "fallback-from-env"
    monkeypatch.setenv("LLM_NOTES_FALLBACK_MODEL", fallback_model)

    # Wire a real LLMService with a fake OpenAI client to verify both:
    # 1. reasoning_content (chain-of-thought) is stripped and never leaked into chat reply
    # 2. LLMOutputLimitError triggers token-multiplier retry and fallback model recovery on stage="meeting_qa"
    requests_seen: list[dict] = []
    side_effects: list = []

    class _StubOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            requests_seen.append(kwargs)
            effect = side_effects.pop(0)
            if isinstance(effect, Exception):
                raise effect
            return effect

    def _make_sdk_response(content: str, reasoning: str | None = None, finish_reason: str = "stop"):
        raw = {
            "choices": [
                {
                    "message": {"content": content, "reasoning_content": reasoning},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 500,
                "completion_tokens_details": {"reasoning_tokens": 450} if reasoning else None,
            },
        }
        msg = SimpleNamespace(content=content, reasoning_content=reasoning)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)],
            model_dump=lambda: raw,
        )

    monkeypatch.setattr(llm_module, "OpenAI", _StubOpenAI)
    llm = LLMService()
    service = PipelineService(llm, VideoService(llm), NotesService())

    # Scenario A: First attempt exhausts output budget on thinking (empty content + finish_reason="length"),
    # second attempt (retry with larger token budget) succeeds and includes reasoning_content that must be stripped.
    secret_cot = "INTERNAL_CHAIN_OF_THOUGHT_DO_NOT_SHOW_IN_CHAT"
    side_effects.extend(
        [
            _make_sdk_response("", reasoning="Spent all tokens thinking...", finish_reason="length"),
            _make_sdk_response(
                "Final visible answer: Rollout is Sunday at 02:00 UTC.",
                reasoning=secret_cot,
                finish_reason="stop",
            ),
        ]
    )

    reply, history = service.query_meeting(
        "When is the rollout window?",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        "Kimi-K2.6",
        reasoning_effort="medium",
    )

    assert reply == "Final visible answer: Rollout is Sunday at 02:00 UTC."
    assert secret_cot not in reply
    assert secret_cot not in history[-1]["content"]
    assert len(requests_seen) == 2
    assert requests_seen[0]["model"] == "Kimi-K2.6"
    assert requests_seen[0]["max_tokens"] == PipelineService.DEFAULT_REASONING_QA_MAX_TOKENS
    assert requests_seen[0]["extra_body"] == {"reasoning": {"effort": "medium"}}
    assert requests_seen[1]["model"] == "Kimi-K2.6"
    assert requests_seen[1]["max_tokens"] > requests_seen[0]["max_tokens"]

    # Scenario B: Both primary attempts hit output limit -> recovers via fallback model ("gpt-4o")
    requests_seen.clear()
    side_effects.extend(
        [
            _make_sdk_response("", reasoning="Still thinking 1...", finish_reason="length"),
            _make_sdk_response("", reasoning="Still thinking 2...", finish_reason="length"),
            _make_sdk_response("Fallback model answer: Alice owns the rollout.", finish_reason="stop"),
        ]
    )

    fallback_reply, fallback_history = service.query_meeting(
        "Who owns the rollout?",
        history,
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        "Kimi-K2.6",
    )
    assert fallback_reply == "Fallback model answer: Alice owns the rollout."
    assert len(fallback_history) == 4
    assert len(requests_seen) == 3
    assert requests_seen[0]["model"] == "Kimi-K2.6"
    assert requests_seen[1]["model"] == "Kimi-K2.6"
    assert requests_seen[2]["model"] == fallback_model


def test_query_meeting_safe_surfaces_friendly_inline_error_and_preserves_context(pipeline):
    ctx = _sample_meeting_context()
    original_notes = ctx["markdown_notes"]
    prior_history = [
        {"role": "user", "content": "Who is leading the rollout?"},
        {"role": "assistant", "content": "Alice is leading the rollout."},
    ]

    def broken_call_llm(messages, **kwargs):
        raise ConnectionError("Connection refused by upstream proxy at localhost:4000")

    pipeline.llm_service.call_llm = broken_call_llm

    reply, updated_history = pipeline.query_meeting_safe(
        "What happens if the migration locks?",
        prior_history,
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )

    assert "Unable to answer the question right now" in reply
    assert "ConnectionError" in reply
    # Prior history turns are preserved and the failed turn is appended inline
    assert len(updated_history) == 4
    assert updated_history[:2] == prior_history
    assert updated_history[2] == {
        "role": "user",
        "content": "What happens if the migration locks?",
    }
    assert updated_history[3] == {"role": "assistant", "content": reply}
    # Meeting context and generated notes remain untouched
    assert ctx["markdown_notes"] == original_notes


def test_fallback_model_comes_only_from_env(monkeypatch):
    """No hardcoded fallback: the value comes from LLM_NOTES_FALLBACK_MODEL (.env)."""
    monkeypatch.delenv("LLM_NOTES_FALLBACK_MODEL", raising=False)
    assert PipelineService._fallback_model() == ""
    monkeypatch.setenv("LLM_NOTES_FALLBACK_MODEL", "  gemini-3.5-flash  ")
    assert PipelineService._fallback_model() == "gemini-3.5-flash"



def test_qa_config_accessors_and_utf8_token_estimators(monkeypatch):
    monkeypatch.delenv("LLM_QA_CONTEXT_WINDOW_TOKENS", raising=False)
    monkeypatch.delenv("LLM_QA_SAFETY_RATIO", raising=False)
    monkeypatch.delenv("LLM_QA_IMAGE_TOKENS_DEFAULT", raising=False)
    assert PipelineService._qa_context_window_tokens() == 128_000
    assert PipelineService._qa_safety_ratio() == pytest.approx(0.90)
    assert PipelineService._qa_image_tokens_default() == 1024

    monkeypatch.setenv("LLM_QA_CONTEXT_WINDOW_TOKENS", "100")
    monkeypatch.setenv("LLM_QA_SAFETY_RATIO", "1.8")
    monkeypatch.setenv("LLM_QA_IMAGE_TOKENS_DEFAULT", "16")
    assert PipelineService._qa_context_window_tokens() == 512
    assert PipelineService._qa_safety_ratio() == pytest.approx(1.0)
    assert PipelineService._qa_image_tokens_default() == 64

    monkeypatch.setenv("LLM_QA_SAFETY_RATIO", "0.01")
    assert PipelineService._qa_safety_ratio() == pytest.approx(0.1)
    monkeypatch.setenv("LLM_QA_SAFETY_RATIO", "nan")
    assert PipelineService._qa_safety_ratio() == pytest.approx(0.90)

    assert PipelineService._estimate_text_tokens("") == 0
    assert PipelineService._estimate_text_tokens("abc") == 1
    assert PipelineService._estimate_text_tokens("abcd") == 2
    assert PipelineService._estimate_text_tokens("中文") == 2  # 6 UTF-8 bytes -> ceil(6/3)=2

    monkeypatch.setenv("LLM_QA_IMAGE_TOKENS_DEFAULT", "512")
    msg_tokens = PipelineService._estimate_message_tokens(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "abc"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,xxx"}},
            ],
        }
    )
    assert msg_tokens == 6 + 1 + 512
    total_tokens = PipelineService._estimate_qa_messages_tokens(
        [{"role": "user", "content": "abc"}], system_prompt="abcdef"
    )
    assert total_tokens == (6 + 1) + (2 + 4)


def test_eviction_pyramid_drops_notes_before_ocr_and_transcript(monkeypatch, pipeline):
    big_notes = "NOTES_MARKER " + ("Derived summary bullet point. " * 120)
    transcript_body = (
        "[00:01:00] Alice: TRANSCRIPT_PRIMARY_FACT is 99.9%. "
        + ("Supporting spoken context sentence. " * 18)
    )
    ctx = PipelineService.build_meeting_context(
        info={"filename": "sync.mp4", "duration_str": "5:00", "resolution": "1920x1080"},
        markdown_notes=big_notes,
        transcript_evidence=transcript_body,
        transcript_source_label="transcript",
        frames=[
            {
                "time_str": "0:45",
                "ocr_text": "OCR_PRIMARY_SLIDE: SLA 99.9%",
                "ocr_keywords": ["sla", "primary"],
            }
        ],
        output_language="English",
        notes_style="Detailed Notes",
    )

    # Size window right at the notes-free baseline so markdown_notes must drop to 0,
    # while OCR and transcript remain completely intact.
    system_prompt = PipelineService._build_qa_system_prompt("English")
    notes_free_grounding = PipelineService._build_qa_grounding_message(ctx, notes_char_limit=0)
    baseline_tokens = PipelineService._estimate_qa_messages_tokens(
        [
            {"role": "user", "content": notes_free_grounding},
            {"role": "user", "content": "What is the SLA?"},
        ],
        system_prompt=system_prompt,
    )
    monkeypatch.setenv("LLM_QA_CONTEXT_WINDOW_TOKENS", str((baseline_tokens + 2) * 2))
    monkeypatch.setenv("LLM_QA_SAFETY_RATIO", "1.0")

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        return "Grounded in transcript and OCR."

    pipeline.llm_service.call_llm = fake_call_llm

    result = pipeline.query_meeting(
        "What is the SLA?",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    reply, _ = result
    assert result.budget_report is not None
    assert result.budget_report.budget_limit_reached is True
    assert result.budget_report.trimmed_sections == ("markdown_notes",)
    assert "Meeting Notes" in reply
    assert "_Note:" in reply

    grounding = pipeline.llm_service.calls[-1]["messages"][0]["content"]
    assert "NOTES_MARKER" not in grounding
    assert "Generated Meeting Minutes:" not in grounding
    assert "OCR_PRIMARY_SLIDE: SLA 99.9%" in grounding
    assert "TRANSCRIPT_PRIMARY_FACT is 99.9%" in grounding


def test_eviction_pyramid_preserves_screenshot_timestamps_when_ocr_trimmed(monkeypatch, pipeline):
    big_ocr = "OCR_NOISE_TEXT " + ("Repeated dashboard metric label. " * 90)
    ctx = PipelineService.build_meeting_context(
        info={"filename": "sync.mp4", "duration_str": "5:00", "resolution": "1920x1080"},
        markdown_notes="NOTES_ONLY_LINE " + ("Summary line. " * 40),
        transcript_evidence="[00:02:15] Bob: TRANSCRIPT_MUST_SURVIVE.",
        transcript_source_label="transcript",
        frames=[
            {
                "time_str": "1:23",
                "ocr_text": big_ocr,
                "ocr_keywords": ["dashboard", "metric", "noise"],
            }
        ],
        output_language="English",
        notes_style="Executive Summary",
    )

    monkeypatch.setenv("LLM_QA_CONTEXT_WINDOW_TOKENS", "1050")
    monkeypatch.setenv("LLM_QA_SAFETY_RATIO", "1.0")

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        return "Screenshot timestamp preserved."

    pipeline.llm_service.call_llm = fake_call_llm

    result = pipeline.query_meeting(
        "When was the screenshot captured?",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    report = result.budget_report
    assert report is not None
    assert report.budget_limit_reached is True
    assert report.trimmed_sections == ("markdown_notes", "frames_ocr")

    grounding = pipeline.llm_service.calls[-1]["messages"][0]["content"]
    assert "NOTES_ONLY_LINE" not in grounding
    assert "[Screenshot 1 at 1:23]: Captured frame." in grounding
    assert "OCR_NOISE_TEXT" not in grounding
    assert "keywords:" not in grounding
    assert "TRANSCRIPT_MUST_SURVIVE" in grounding


def test_eviction_pyramid_trims_transcript_only_as_last_resort(monkeypatch, pipeline):
    long_tx = "TX_START " + ("Detailed verbatim sentence. " * 80) + " TX_END"
    ctx = PipelineService.build_meeting_context(
        info={"filename": "sync.mp4", "duration_str": "5:00", "resolution": "1920x1080"},
        markdown_notes="Notes content.",
        transcript_evidence=long_tx,
        transcript_source_label="transcript",
        frames=[{"time_str": "0:30", "ocr_text": "Slide OCR", "ocr_keywords": ["slide"]}],
        output_language="English",
        notes_style="Executive Summary",
    )

    monkeypatch.setenv("LLM_QA_CONTEXT_WINDOW_TOKENS", "1000")
    monkeypatch.setenv("LLM_QA_SAFETY_RATIO", "1.0")  # usable=1000, available_input=500

    pipeline.llm_service.call_llm = lambda messages, **kwargs: "Last resort ok."
    result = pipeline.query_meeting(
        "Summary?",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    report = result.budget_report
    assert report is not None
    assert report.budget_limit_reached is True
    assert report.trimmed_sections == (
        "markdown_notes",
        "frames_ocr",
        "transcript_evidence",
    )


def test_reserved_completion_clamps_to_half_window_and_caps_length_retry(monkeypatch, pipeline):
    ctx = _sample_meeting_context()
    monkeypatch.setenv("LLM_QA_CONTEXT_WINDOW_TOKENS", "512")
    monkeypatch.setenv("LLM_QA_SAFETY_RATIO", "1.0")

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        return "Compact answer."

    pipeline.llm_service.call_llm = fake_call_llm

    result = pipeline.query_meeting(
        "Who owns rollout?",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        "Kimi-K2.6",
    )
    report = result.budget_report
    assert report is not None
    assert report.context_window_tokens == 512
    assert report.usable_window_tokens == 512
    assert report.reserved_completion_tokens == 256
    assert pipeline.llm_service.calls[-1]["kwargs"]["max_tokens"] == 256

    # Also verify length-retry ceiling respects usable_window // 2 on stage="meeting_qa"
    monkeypatch.setenv("LLM_QA_CONTEXT_WINDOW_TOKENS", "10000")
    monkeypatch.setenv("LLM_QA_SAFETY_RATIO", "0.90")  # usable=9000, half=4500
    seen_max_tokens: list[int] = []

    def retrying_call_llm(messages, **kwargs):
        seen_max_tokens.append(kwargs["max_tokens"])
        if len(seen_max_tokens) == 1:
            raise LLMOutputLimitError(
                model=kwargs["model"],
                requested_max_tokens=kwargs["max_tokens"],
                response=LLMResponse(content="", finish_reason="length"),
                stage="meeting_qa",
            )
        return "Recovered within window half."

    pipeline.llm_service.call_llm = retrying_call_llm
    res_retry = pipeline.query_meeting(
        "Who owns rollout?",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        "gpt-4o",
    )
    assert res_retry[0] == "Recovered within window half."
    assert seen_max_tokens == [4000, 4500]


def test_explicit_reasoning_effort_scales_reservation_but_keeps_gpt4o_max_tokens(
    monkeypatch, pipeline
):
    ctx = _sample_meeting_context()
    monkeypatch.delenv("LLM_NOTES_QA_MAX_TOKENS", raising=False)

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        return "Done."

    pipeline.llm_service.call_llm = fake_call_llm

    res_none = pipeline.query_meeting(
        "Question?",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        "gpt-4o",
        reasoning_effort="none",
    )
    assert res_none[0] == "Done."
    assert res_none.budget_report is not None
    assert res_none.budget_report.reserved_completion_tokens == PipelineService.DEFAULT_QA_MAX_TOKENS
    assert pipeline.llm_service.calls[-1]["kwargs"]["max_tokens"] == PipelineService.DEFAULT_QA_MAX_TOKENS

    res_low = pipeline.query_meeting(
        "Question?",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        "gpt-4o",
        reasoning_effort="low",
    )
    assert res_low[0] == "Done."
    assert res_low.budget_report is not None
    assert (
        res_low.budget_report.reserved_completion_tokens
        == PipelineService.DEFAULT_REASONING_QA_MAX_TOKENS
    )
    assert pipeline.llm_service.calls[-1]["kwargs"]["max_tokens"] == PipelineService.DEFAULT_QA_MAX_TOKENS


def test_inline_notices_only_appear_when_budget_or_digest_triggered(pipeline):
    normal_ctx = _sample_meeting_context(transcript_source_label="transcript")
    digest_ctx = _sample_meeting_context(
        transcript_source_label="condensed transcript digest generated from all transcript segments"
    )

    pipeline.llm_service.call_llm = lambda messages, **kwargs: "Exact clean reply."

    res_normal = pipeline.query_meeting(
        "Normal question?",
        [],
        normal_ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    assert res_normal[0] == "Exact clean reply."
    assert res_normal.budget_report is not None
    assert res_normal.budget_report.budget_limit_reached is False
    assert res_normal.budget_report.is_condensed_digest is False

    res_digest = pipeline.query_meeting(
        "Digest question?",
        [],
        digest_ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    assert res_digest[0].startswith("Exact clean reply.")
    assert "condensed Transcript digest" in res_digest[0]
    assert res_digest.budget_report is not None
    assert res_digest.budget_report.is_condensed_digest is True
    assert res_digest.budget_report.budget_limit_reached is False


def test_normalize_chat_history_and_token_estimator_multimodal_items(monkeypatch, tmp_path):
    img_path = tmp_path / "note_sketch.png"
    history = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Text-only list item"}],
        },
        {
            "role": "user",
            "content": [{"path": str(img_path)}, "Circled box?"],
        },
        {
            "role": "user",
            "content": [
                {"type": "file", "file": {"path": str(img_path)}},
                {"type": "text", "text": "File-dict format"},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}}
            ],
        },
    ]

    normalized = PipelineService._normalize_chat_history(history)
    # Text-only list flattens to plain str
    assert normalized[0] == {"role": "user", "content": "Text-only list item"}
    # Gradio 6 file-path items and image_url blocks are preserved
    assert isinstance(normalized[1]["content"], list)
    assert normalized[1]["content"][0] == {"path": str(img_path)}
    assert isinstance(normalized[2]["content"], list)
    assert normalized[2]["content"][0] == {"type": "file", "file": {"path": str(img_path)}}
    assert isinstance(normalized[3]["content"], list)
    assert normalized[3]["content"][0] == {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,abc"},
    }

    monkeypatch.setenv("LLM_QA_IMAGE_TOKENS_DEFAULT", "512")
    file_msg_tokens = PipelineService._estimate_message_tokens(normalized[1])
    # overhead(6) + image_default(512) + "Circled box?"(12 bytes -> 4 tokens)
    assert file_msg_tokens == 6 + 512 + 4
    mapped_tokens = PipelineService._estimate_message_tokens(
        normalized[1], image_token_map={str(img_path): 255}
    )
    assert mapped_tokens == 6 + 255 + 4


def test_eviction_strips_older_chat_images_before_dropping_history_turns(
    monkeypatch, pipeline, tmp_path
):
    from PIL import Image

    ctx = _sample_meeting_context()
    old_img = tmp_path / "old_annotated_frame.png"
    Image.new("RGB", (1024, 1024), (255, 128, 0)).save(old_img, format="PNG")
    # 1024x1024 -> 85 + 170 * 2 * 2 = 765 tokens

    prior_history = [
        {
            "role": "user",
            "content": [{"path": str(old_img)}, "PRIOR_IMG_TURN_Q: What is circled here?"],
        },
        {
            "role": "assistant",
            "content": "PRIOR_IMG_TURN_A: That is the Sunday rollout window.",
        },
    ]

    system_prompt = PipelineService._build_qa_system_prompt("English")
    # Compute token budget that fits stripped history + grounding + new question,
    # but CANNOT fit the 765-token historical image.
    stripped_history = PipelineService._strip_images_from_history(prior_history)
    grounding = PipelineService._build_qa_grounding_message(ctx)
    stripped_total = PipelineService._estimate_qa_messages_tokens(
        [
            {"role": "user", "content": grounding},
            *stripped_history,
            {"role": "user", "content": "Follow-up question?"},
        ],
        system_prompt=system_prompt,
    )
    # available_input_tokens = usable - reserved_completion; use safety=1.0 and tiny max_tokens
    # Size window so stripped_total fits (< stripped_total + 122), while unstripped (~1411) exceeds it.
    monkeypatch.setenv("LLM_QA_CONTEXT_WINDOW_TOKENS", str(stripped_total + 250))
    monkeypatch.setenv("LLM_QA_SAFETY_RATIO", "1.0")
    monkeypatch.setenv("LLM_NOTES_QA_MAX_TOKENS", "128")

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        return "Answer after stripping older image."

    pipeline.llm_service.call_llm = fake_call_llm
    result = pipeline.query_meeting(
        "Follow-up question?",
        prior_history,
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    report = result.budget_report
    assert report is not None
    assert report.budget_limit_reached is True
    assert report.trimmed_sections == ("chat_images",)
    assert "chat_history" not in report.trimmed_sections

    sent = pipeline.llm_service.calls[-1]["messages"]
    assert sent[1]["role"] == "user"
    assert isinstance(sent[1]["content"], str)
    assert "[User attached image]" in sent[1]["content"]
    assert "PRIOR_IMG_TURN_Q" in sent[1]["content"]
    assert "PRIOR_IMG_TURN_A" in sent[2]["content"]


def test_missing_historical_temp_image_gracefully_substitutes_placeholder(
    pipeline, tmp_path
):
    ctx = _sample_meeting_context()
    missing_img = tmp_path / "deleted_temp_file.png"
    prior_history = [
        {"role": "user", "content": [{"path": str(missing_img)}, "Check this diagram"]},
        {"role": "assistant", "content": "Looks good."},
    ]

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        return "Handled missing file."

    pipeline.llm_service.call_llm = fake_call_llm
    result = pipeline.query_meeting(
        "And next steps?",
        prior_history,
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
    )
    assert result[0] == "Handled missing file."
    assert result.budget_report is not None
    assert result.budget_report.budget_limit_reached is False

    sent = pipeline.llm_service.calls[-1]["messages"]
    assert "[User attached image]" in sent[1]["content"]
    assert "Check this diagram" in sent[1]["content"]


def test_oversized_current_attachment_sends_anyway_with_budget_limit_reached(
    monkeypatch, pipeline, tmp_path
):
    from PIL import Image

    ctx = _sample_meeting_context()
    large_img = tmp_path / "large_diagram.png"
    Image.new("RGB", (1568, 1568), (50, 90, 130)).save(large_img, format="PNG")
    # 1568x1568 -> 4*4=16 tiles -> 85 + 170*16 = 2805 tokens

    # Minimum usable window is 512 -> available_input = 256, smaller than 2805-token image
    monkeypatch.setenv("LLM_QA_CONTEXT_WINDOW_TOKENS", "512")
    monkeypatch.setenv("LLM_QA_SAFETY_RATIO", "1.0")

    def fake_call_llm(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        return "Processed large diagram."

    pipeline.llm_service.call_llm = fake_call_llm
    result = pipeline.query_meeting(
        "What does this diagram say?",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        PROXY_ARGS["model"],
        attachments=[str(large_img)],
    )
    assert result.budget_report is not None
    assert result.budget_report.budget_limit_reached is True

    sent_last = pipeline.llm_service.calls[-1]["messages"][-1]
    assert isinstance(sent_last["content"], list)
    assert any(
        isinstance(part, dict) and part.get("type") == "image_url"
        for part in sent_last["content"]
    )


def test_vision_unsupported_error_surfaces_inline_on_new_attachment_and_retries_stripped_on_followup(
    pipeline, tmp_path
):
    from PIL import Image

    ctx = _sample_meeting_context()
    img_path = tmp_path / "diagram.png"
    Image.new("RGB", (256, 256), (10, 20, 30)).save(img_path, format="PNG")

    # 1. Expanded vision-unsupported error detection hints
    for sample_msg in (
        "Invalid input: expected a string, got array",
        "This model does not support multimodal inputs",
        "text-only model cannot read images",
        "image input not supported for this deployment",
        "unsupported content block type",
    ):
        assert PipelineService._is_vision_unsupported_error(RuntimeError(sample_msg))

    # 2. New attachment against text-only model -> actionable inline feedback mentioning Provider Settings / Chat Attachment
    def fail_vision(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        raise RuntimeError("Invalid input: expected a string (text-only model)")

    pipeline.llm_service.call_llm = fail_vision
    safe_reply, safe_hist = pipeline.query_meeting_safe(
        "Read this slide",
        [],
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        "text-only-model",
        attachments=[str(img_path)],
    )
    assert "Provider Settings" in safe_reply
    assert "Chat Attachment" in safe_reply
    assert len(safe_hist) == 2
    assert safe_hist[0]["content"] == [{"path": str(img_path)}, "Read this slide"]
    assert safe_hist[1]["content"] == safe_reply

    with pytest.raises(MeetingNotesError, match="Provider Settings"):
        pipeline.query_meeting(
            "Read this slide",
            [],
            ctx,
            PROXY_ARGS["base_url"],
            PROXY_ARGS["api_key"],
            "text-only-model",
            attachments=[str(img_path)],
        )

    # 3. No new attachment, switched to text-only model mid-session with image in prior history ->
    #    automatically strips prior-turn images to "[User attached image]" and retries once!
    pipeline.llm_service.calls.clear()
    prior_with_image = [
        {"role": "user", "content": [{"path": str(img_path)}, "Earlier image question"]},
        {"role": "assistant", "content": "Earlier vision answer."},
    ]

    def reject_only_when_image_present(messages, **kwargs):
        pipeline.llm_service.calls.append({"messages": messages, "kwargs": kwargs})
        has_img = any(
            isinstance(m.get("content"), list)
            and any(
                isinstance(p, dict) and p.get("type") == "image_url"
                for p in m["content"]
            )
            for m in messages
        )
        if has_img:
            raise RuntimeError("multimodal image input not supported on text-only-model")
        return "Retried cleanly with text-only history."

    pipeline.llm_service.call_llm = reject_only_when_image_present
    retry_reply, retry_hist = pipeline.query_meeting(
        "Summarize what we discussed.",
        prior_with_image,
        ctx,
        PROXY_ARGS["base_url"],
        PROXY_ARGS["api_key"],
        "text-only-model",
    )
    assert retry_reply == "Retried cleanly with text-only history."
    assert len(pipeline.llm_service.calls) == 2
    retried_messages = pipeline.llm_service.calls[1]["messages"]
    assert "[User attached image]" in retried_messages[1]["content"]
    assert "Earlier image question" in retried_messages[1]["content"]
    # UI history keeps original Gradio file-path items intact
    assert retry_hist[0]["content"] == [{"path": str(img_path)}, "Earlier image question"]

