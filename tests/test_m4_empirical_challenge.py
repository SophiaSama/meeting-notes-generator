"""Empirical challenge tests for progress mapping, timing, transcript-only skipping, and error classification."""

from __future__ import annotations

import html
import itertools
import json
from typing import Any
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from meeting_notes.views import (
    classify_error,
    format_elapsed_time,
    format_stage_progress,
    map_progress_to_stage,
    render_error_banner,
)
from meeting_notes.web import create_web_app


def _read_sse(client: TestClient, session_id: str, job_id: str) -> list[tuple[str, dict[str, Any]]]:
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


class TestSSEProgressStreamingAdversarial:
    """Stress-test web SSE progress streaming with out-of-order, indeterminate, and transcript-only runs."""

    def test_out_of_order_and_indeterminate_progress_streams_canonical_stages(self):
        mock_pipeline = MagicMock()

        def fake_run(*args, **kwargs):
            prog = kwargs["progress"]
            prog(None, desc="Starting worker thread...")
            prog(0.8, desc="Summarizing")
            prog(0.2, desc="")
            prog(0.5, desc="")
            prog(1.0, desc="Done!")
            return [], "## Summary", "<h2>Summary</h2>", None, {"markdown_notes": "ok"}

        mock_pipeline.run_pipeline_safe.side_effect = fake_run
        mock_pipeline._is_valid_meeting_context.return_value = True

        client = TestClient(create_web_app(pipeline_service=mock_pipeline))
        sid = client.post("/api/sessions").json()["session_id"]
        job_id = client.post(
            f"/api/sessions/{sid}/generate",
            json={"base_url": "http://localhost:4000", "api_key": "k", "model": "m"},
        ).json()["job_id"]

        events = _read_sse(client, sid, job_id)
        stages = [data["stage"] for name, data in events if name == "progress"]
        assert stages == [
            "Extracting Screenshots",
            "Extracting Screenshots",
            "Summarizing",
            "Extracting Screenshots",
            "Transcribing",
            "Done",
            "Done",
        ]
        assert events[-1][0] == "complete"

    def test_simulated_transcript_only_run_sse_never_emits_video_stages(self, tmp_path):
        mock_pipeline = MagicMock()
        transcript_path = tmp_path / "t.txt"
        transcript_path.write_text("Hello world", encoding="utf-8")

        def fake_run(*args, **kwargs):
            prog = kwargs["progress"]
            for frac, desc in [
                (0.10, "Reading uploaded transcript..."),
                (0.57, "Condensing long transcript in segments..."),
                (0.62, "Calling gpt-4o..."),
                (0.83, "Building HTML output..."),
                (1.0, "Done!"),
            ]:
                prog(frac, desc=desc)
            return [], "## Summary", "<h2>Summary</h2>", None, {"markdown_notes": "ok"}

        mock_pipeline.run_pipeline_safe.side_effect = fake_run
        mock_pipeline._is_valid_meeting_context.return_value = True

        client = TestClient(create_web_app(pipeline_service=mock_pipeline))
        sid = client.post("/api/sessions").json()["session_id"]
        with transcript_path.open("rb") as fh:
            client.post(
                f"/api/sessions/{sid}/upload",
                files={"file": (transcript_path.name, fh, "text/plain")},
                data={"kind": "auto"},
            )
        job_id = client.post(
            f"/api/sessions/{sid}/generate",
            json={"base_url": "http://localhost:4000", "api_key": "k", "model": "m"},
        ).json()["job_id"]

        events = _read_sse(client, sid, job_id)
        progress_events = [data for name, data in events if name == "progress"]
        stages_visited = [e["stage"] for e in progress_events]
        assert all(e["transcript_only"] is True for e in progress_events)
        assert "Extracting Screenshots" not in stages_visited
        assert "Transcribing" not in stages_visited
        assert stages_visited[-1] == "Done"


class TestElapsedTimeBoundaryDurations:
    """Stress-test elapsed time formatting across exact boundary durations."""

    @pytest.mark.parametrize(
        "elapsed, expected_substr",
        [
            (0.0, "(0s)"),
            (0.4, "(0s)"),
            (1.0, "(1s)"),
            (59.0, "(59s)"),
            (59.4, "(59s)"),
            (60.0, "(1m 00s)"),
            (61.0, "(1m 01s)"),
            (119.0, "(1m 59s)"),
            (120.0, "(2m 00s)"),
            (3599.0, "(59m 59s)"),
            (3600.0, "(60m 00s)"),
            (7265.0, "(121m 05s)"),
            (-1.0, "(0s)"),
            (-50.0, "(0s)"),
        ],
    )
    def test_format_stage_progress_boundaries(self, elapsed: float, expected_substr: str):
        rendered = format_stage_progress("Transcribing", elapsed)
        assert expected_substr in rendered
        assert 'role="status"' in rendered
        assert 'aria-live="polite"' in rendered
        assert format_elapsed_time(elapsed) in expected_substr

    def test_format_stage_progress_done_vs_active_styling(self):
        active_html = format_stage_progress("Summarizing", 15.0)
        assert "stage-spinner" in active_html
        assert "stage-done" not in active_html
        assert "✓" not in active_html

        done_html = format_stage_progress("Done", 45.0)
        assert "stage-done" in done_html
        assert "✓" in done_html
        assert "stage-check" in done_html


class TestTranscriptOnlySkippingProperty:
    """Property-based verification that transcript-only runs bypass video stages."""

    def test_exhaustive_cartesian_transcript_only_invariants(self):
        """For any fraction and description, transcript-only runs NEVER produce video stages."""
        test_fractions = [None, -0.5, 0.0, 0.05, 0.20, 0.34, 0.35, 0.50, 0.59, 0.60, 0.80, 1.0, 2.0]
        test_descs = [
            "",
            None,
            "Extracting frames (30s)...",
            "Extracting screenshots...",
            "Reading video metadata...",
            "Preparing video...",
            "Transcribing audio chunk 1...",
            "Calling model...",
            "Summarizing...",
            "Done!",
            "Random pipeline event",
        ]

        forbidden_stages = {"Extracting Screenshots", "Transcribing"}

        for frac, desc in itertools.product(test_fractions, test_descs):
            stage = map_progress_to_stage(frac, desc, is_transcript_only=True)
            assert stage in {"Summarizing", "Done"}, f"Unexpected stage '{stage}' for fraction={frac}, desc={desc}"
            assert stage not in forbidden_stages, f"Forbidden stage '{stage}' leaked in transcript-only mode!"


class TestErrorBannerActionableAdversarial:
    """Adversarial testing of error banner classification, escaping, and web lifecycle."""

    @pytest.mark.parametrize(
        "error_str, expected_cause_substr, expected_fix_substr",
        [
            (
                "openai.AuthenticationError: Error code: 401 - {'error': {'message': 'Incorrect API key provided'}}",
                "API key",
                "Provider Settings",
            ),
            (
                "HTTPError: 403 Forbidden: Account credits exhausted or access denied",
                "API key",
                "Provider Settings",
            ),
            (
                "subprocess.CalledProcessError: Command '['ffmpeg', '-i', ...] returned non-zero exit status 127",
                "FFmpeg",
                "PATH",
            ),
            (
                "[WinError 2] The system cannot find the file specified: 'ffmpeg.exe'",
                "FFmpeg",
                "PATH",
            ),
            (
                "BadRequestError: Error code: 413 - {'error': {'message': 'Request entity too large, max_tokens exceeded'}}",
                "limits",
                "screenshot interval",
            ),
            (
                "ContextWindowExceededError: Model maximum context length is 128000 tokens",
                "limits",
                "screenshot interval",
            ),
            (
                "Please upload a video file or a transcript file first.",
                "Missing Recording or Transcript",
                "Add a Recording or Transcript",
            ),
        ],
    )
    def test_classify_error_known_patterns(self, error_str: str, expected_cause_substr: str, expected_fix_substr: str):
        cause, fix = classify_error(error_str)
        assert expected_cause_substr.lower() in cause.lower()
        assert expected_fix_substr.lower() in fix.lower()

    def test_classify_error_long_message_truncation(self):
        """Very long unknown error strings are truncated cleanly to prevent UI blowout."""
        long_err = "InternalSystemFailure: " + ("x" * 2000)
        cause, fix = classify_error(long_err)
        assert len(cause) <= 265
        assert "Check application logs" in fix

    def test_render_error_banner_xss_escaping(self):
        """Malicious code in error cause and fix is HTML-escaped."""
        xss_cause = "<script>alert('pwned')</script>"
        xss_fix = "<img src='x' onerror='alert(2)'>"
        rendered = render_error_banner(xss_cause, xss_fix)

        assert "<script>" not in rendered
        assert "<img" not in rendered
        assert html.escape(xss_cause) in rendered
        assert html.escape(xss_fix) in rendered
        assert 'role="alert"' in rendered
        assert "onclick=" in rendered
        assert 'aria-label="Dismiss error"' in rendered

    def test_full_error_lifecycle_generate_and_reset(self):
        """Error -> SSE error banner payload -> reset -> success."""
        mock_pipeline = MagicMock()
        client = TestClient(create_web_app(pipeline_service=mock_pipeline))
        sid = client.post("/api/sessions").json()["session_id"]

        # Step 1: Trigger failure
        mock_pipeline.run_pipeline_safe.return_value = (
            [],
            "Generation failed. Error: 401 Unauthorized",
            "",
            None,
            None,
        )
        mock_pipeline._is_valid_meeting_context.return_value = False

        job_err = client.post(
            f"/api/sessions/{sid}/generate",
            json={"base_url": "https://api.openai.com", "api_key": "key", "model": "model"},
        ).json()["job_id"]
        err_events = _read_sse(client, sid, job_err)
        err_payload = next(data for name, data in err_events if name == "error")
        assert err_payload["cause"] == "Invalid or missing API key."

        # Step 2: Reset
        assert client.post(f"/api/sessions/{sid}/reset").status_code == 200

        # Step 3: Success
        mock_pipeline.run_pipeline_safe.return_value = (
            [],
            "Meeting Notes content",
            "<p>Notes</p>",
            "out.html",
            {"meeting_notes": "content"},
        )
        mock_pipeline._is_valid_meeting_context.return_value = True

        job_ok = client.post(
            f"/api/sessions/{sid}/generate",
            json={"base_url": "https://api.openai.com", "api_key": "key", "model": "model"},
        ).json()["job_id"]
        ok_events = _read_sse(client, sid, job_ok)
        complete_payload = next(data for name, data in ok_events if name == "complete")
        assert complete_payload["notes_markdown"] == "Meeting Notes content"
        assert complete_payload["preview_html"] == "<p>Notes</p>"
        assert len(complete_payload["versions"]) == 1
        assert complete_payload["active_generation_id"]
        assert complete_payload["budget_status"]
