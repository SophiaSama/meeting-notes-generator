"""Automated terminology and glossary conformance test suite."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from meeting_notes.views import (
    STARTER_QUESTIONS,
    classify_error,
    map_progress_to_stage,
    render_empty_state,
)
from meeting_notes.web import create_web_app


class TestWebUITerminology:
    """Validate all visible UI labels served by the modern web workspace."""

    @pytest.fixture
    def client(self):
        return TestClient(create_web_app())

    def test_app_title_and_header(self, client: TestClient):
        html_text = client.get("/").text
        assert "<title>Meeting Notes Helper</title>" in html_text
        assert "Meeting Notes Helper" in html_text
        assert "data-art-theme" not in html_text

    def test_provider_settings_terminology(self, client: TestClient):
        html_text = client.get("/").text
        assert "Provider Settings" in html_text
        assert "LLM Provider Settings" not in html_text

    def test_input_component_labels(self, client: TestClient):
        html_text = client.get("/").text
        assert "Recording" in html_text
        assert "Transcript" in html_text

    def test_notes_style_and_language_labels(self, client: TestClient):
        html_text = client.get("/").text
        assert "Notes Style" in html_text
        assert "Meeting Notes language" in html_text
        assert "Output language" not in html_text

    def test_generate_and_reset_button_labels(self, client: TestClient):
        html_text = client.get("/").text
        assert "Generate Meeting Notes" in html_text
        assert ">Reset<" in html_text

    def test_results_pane_labels_and_tabs(self, client: TestClient):
        html_text = client.get("/").text
        assert "Rendered Meeting Notes" in html_text
        assert "Copy Markdown" in html_text
        assert "Export Preview" in html_text
        assert "Download HTML" in html_text
        assert "Screenshots" in html_text
        assert "No Meeting Notes yet" in html_text
        assert "Add a Recording or Transcript to begin" in html_text

    def test_chat_component_labels(self, client: TestClient):
        html_text = client.get("/").text
        assert "Meeting Chat" in html_text
        assert "Ask a question about the meeting..." in html_text
        assert "Notes Version" in html_text
        assert "Attach Image" in html_text
        assert "Export to Obsidian" in html_text
        assert "Obsidian Vault Path" in html_text
        assert "Prepare Obsidian Export" in html_text
        cfg = client.get("/api/config").json()
        assert cfg["starter_questions"] == STARTER_QUESTIONS

        new_ui_labels = [
            "Notes Version",
            "Meeting Chat",
            "Ask a question about the meeting...",
            "Attach Image",
            "Clear Chat",
            "Export to Obsidian",
            "Obsidian Vault Path",
            "Prepare Obsidian Export",
        ]
        avoided_terms = ("minutes", "video", "frame", "chatbot")
        for label in new_ui_labels:
            lowered = label.lower()
            for term in avoided_terms:
                assert term not in lowered, (
                    f"Avoided GLOSSARY.md term {term!r} found in UI label {label!r}"
                )


class TestViewsHelpersTerminology:
    """Validate presentation strings emitted by pure view helpers."""

    def test_empty_state_copy(self):
        html_str = render_empty_state()
        assert "No Meeting Notes yet" in html_str
        assert "Add a Recording or Transcript to begin" in html_str
        assert "video" not in html_str.lower()

    def test_canonical_stages(self):
        stages = {
            map_progress_to_stage(0.1, "metadata"),
            map_progress_to_stage(0.4, "transcribing"),
            map_progress_to_stage(0.7, "summarizing"),
            map_progress_to_stage(1.0, "done"),
        }
        assert stages == {"Extracting Screenshots", "Transcribing", "Summarizing", "Done"}

    def test_error_banner_vocabulary(self):
        _cause, fix = classify_error("401 Unauthorized")
        assert "Provider Settings" in fix
        _cause, fix = classify_error("file too large")
        assert "screenshot" in fix.lower()

    def test_starter_questions(self):
        assert "What were the action items?" in STARTER_QUESTIONS
        assert "Who owns what?" in STARTER_QUESTIONS


class TestReadmeTerminology:
    """Validate README.md against obsolete and canonical terms."""

    @pytest.fixture
    def readme_text(self) -> str:
        readme_path = Path(__file__).resolve().parent.parent / "README.md"
        return readme_path.read_text(encoding="utf-8")

    def test_no_obsolete_ui_labels_in_readme(self, readme_text: str):
        forbidden_phrases = [
            "LLM Provider Settings",
            "Markdown Notes",
            "HTML Preview",
            "**Video Recording**",
            "Meeting Notes Agent",
            "Captured Screenshots",
        ]
        for phrase in forbidden_phrases:
            assert phrase not in readme_text, f"Obsolete phrase '{phrase}' found in README.md"

    def test_canonical_ui_labels_in_readme(self, readme_text: str):
        required_phrases = [
            "Meeting Notes Helper",
            "Provider Settings",
            "Rendered Meeting Notes",
            "Copy Markdown",
            "Download HTML",
            "Meeting Chat",
            "Extracting Screenshots",
            "Transcribing",
            "Summarizing",
            "Notes Style",
            "Add a Recording or Transcript to begin",
        ]
        for phrase in required_phrases:
            assert phrase in readme_text, f"Required canonical phrase '{phrase}' missing from README.md"
