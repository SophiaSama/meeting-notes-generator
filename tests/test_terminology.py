"""Automated terminology and glossary conformance test suite."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from meeting_notes.views import (
    STARTER_QUESTIONS,
    classify_error,
    map_progress_to_stage,
    render_empty_state,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_GLOSSARY_PATTERNS = [
    r"\bmeeting notes agent\b",
    r"\bmeeting notes generator\b",
    r"\bvideos?\b",
    r"\buploads?\b",
    r"\bmedia\b",
    r"\bcaptions?\b",
    r"\bscripts?\b",
    r"\bframes?\b",
    r"\bslides?\b",
    r"\bimages?\b",
    r"\bminutes\b",
    r"\bsummar(?:y|ies)\b",
    r"\breports?\b",
    r"\boutputs?\b",
    r"\bformats?\b",
    r"\btemplates?\b",
    r"\bchatbots?\b",
    r"\bq&a bots?\b",
    r"\bbackends?\b",
    r"\bllm settings\b",
    r"\bsnapshots?\b",
    r"\brevisions?\b",
    r"\bchat screenshots?\b",
]

# Exact legacy MCP identifiers, artifact suffixes, URIs, and canonical Notes Style
# titles that legitimately contain words from FORBIDDEN_GLOSSARY_PATTERNS.
_ALLOWED_SKILL_IDENTIFIERS_RE = re.compile(
    r"(?:"
    r"mcp__plugin_meeting-notes-helper_meeting-notes-helper__[a-z0-9_]+"
    r"|meeting-notes://minutes/(?:latest|list)"
    r"|artifacts/meeting_minutes/"
    r"|\.minutes\.md"
    r"|\b(?:get_video_info|list_meeting_minutes|get_meeting_minutes|get_latest_meeting_minutes)\b"
    r"|\b(?:video_path|max_frames|minutes_file|minutes_path|output_language|image_path)\b"
    r"|minutes-file"
    r"|Executive Summary"
    r"|Technical Minutes"
    r")"
)


def _assert_glossary_clean(text: str, location: str, *, allow_skill_identifiers: bool = False) -> None:
    candidate = _ALLOWED_SKILL_IDENTIFIERS_RE.sub(" ", text) if allow_skill_identifiers else text
    lowered = candidate.lower()
    for pattern in FORBIDDEN_GLOSSARY_PATTERNS:
        assert not re.search(pattern, lowered), (
            f"Forbidden GLOSSARY.md pattern {pattern!r} found in {location}: {text!r}"
        )


def _parse_skill_frontmatter(skill_text: str, path: Path) -> tuple[dict[str, object], str]:
    """Parse minimal YAML frontmatter from a SKILL.md file using stdlib only."""
    lines = skill_text.splitlines()
    assert lines and lines[0].strip() == "---", f"{path} must start with YAML frontmatter '---'"
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    assert end_idx is not None, f"{path} is missing closing YAML frontmatter '---'"

    fm: dict[str, object] = {}
    current_list_key: str | None = None
    for raw_line in lines[1:end_idx]:
        if not raw_line.strip() or raw_line.strip().startswith("#"):
            continue
        if raw_line.startswith("  - ") or raw_line.startswith("- "):
            assert current_list_key is not None, f"Unexpected list item in {path}: {raw_line!r}"
            item = raw_line.split("- ", 1)[1].strip().strip("\"'")
            fm_list = fm[current_list_key]
            assert isinstance(fm_list, list)
            fm_list.append(item)
            continue

        assert ":" in raw_line, f"Invalid frontmatter line in {path}: {raw_line!r}"
        key, raw_val = raw_line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()
        if not val:
            fm[key] = []
            current_list_key = key
        else:
            current_list_key = None
            if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                val = val[1:-1]
            fm[key] = val

    body = "\n".join(lines[end_idx + 1 :])
    return fm, body


class TestGradioUITerminology:
    """Validate all visible UI component labels in MeetingNotesApp."""

    @pytest.fixture
    def app(self):
        pytest.importorskip("gradio")
        from meeting_notes.ui import MeetingNotesApp

        return MeetingNotesApp()

    def test_app_title_and_header(self, app: MeetingNotesApp):
        assert app.demo.title == "Meeting Notes Helper"

    def test_provider_settings_terminology(self, app: MeetingNotesApp):
        # Accordion label must be 'Provider Settings', not 'LLM Provider Settings'
        assert app.provider_accordion.label == "Provider Settings"
        assert "LLM Provider Settings" not in app.provider_accordion.label

    def test_input_component_labels(self, app: MeetingNotesApp):
        assert app.video_input.label == "Recording"
        assert app.transcript_input.label == "Transcript (optional, skips Recording processing)"

    def test_notes_style_and_language_labels(self, app: MeetingNotesApp):
        blocks_dict = app.demo.blocks
        labels = [getattr(b, "label", None) for b in blocks_dict.values()]
        assert "Notes Style" in labels
        assert "Meeting Notes language" in labels
        assert "Output language" not in labels

    def test_generate_and_reset_button_labels(self, app: MeetingNotesApp):
        assert app.generate_btn.value == "Generate Meeting Notes"
        assert app.reset_btn.value == "Reset"

    def test_results_pane_labels_and_tabs(self, app: MeetingNotesApp):
        assert app.screenshots_gallery.label == "Screenshots"
        assert app.copy_md_btn.value == "Copy Markdown"
        assert getattr(app.download_btn, "label", None) == "Download HTML"
        assert app.html_notes.label == "Rendered Meeting Notes"

    def test_chat_component_labels(self, app: MeetingNotesApp):
        assert app.chatbot.label == "Meeting Chat"
        assert "Meeting Notes" in app.chatbot.placeholder
        assert app.chat_input.placeholder == "Ask a question about the meeting..."
        assert app.notes_version_selector.label == "Meeting Notes version"

        new_ui_labels = [
            app.notes_version_selector.label,
            app.chat_input.label,
            app.chat_input.placeholder,
            app.chatbot.label,
            app.chatbot.placeholder,
            app.send_btn.value,
            app.clear_chat_btn.value,
        ]
        avoided_terms = ("minutes", "video", "frame", "chatbot")
        for label in new_ui_labels:
            lowered = str(label or "").lower()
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

    def test_claude_code_plugin_docs_in_readme(self, readme_text: str):
        required_plugin_phrases = [
            "Claude Code Plugin",
            "claude --plugin-dir .",
            "${CLAUDE_PLUGIN_DATA}",
            "/meeting-notes-helper:generate-notes",
            "/meeting-notes-helper:meeting-chat",
            "/meeting-notes-helper:export-obsidian",
            "llm_base_url",
            "llm_api_key",
            "llm_model",
            "gemini_api_key",
            "obsidian_vault_path",
            "uv",
            "ffmpeg",
        ]
        for phrase in required_plugin_phrases:
            assert phrase in readme_text, f"Claude Code plugin phrase '{phrase}' missing from README.md"


class TestPluginManifestTerminology:
    """Verify GLOSSARY.md conformance across .claude-plugin manifests and userConfig."""

    def test_plugin_json_glossary_conformance(self):
        plugin_data = json.loads(
            (REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
        )
        assert "Meeting Notes Helper" in plugin_data["description"]
        _assert_glossary_clean(plugin_data["description"], "plugin.json description")
        for kw in plugin_data.get("keywords", []):
            _assert_glossary_clean(kw, "plugin.json keywords")

        for key, entry in plugin_data.get("userConfig", {}).items():
            _assert_glossary_clean(entry["title"], f"plugin.json userConfig.{key}.title")
            _assert_glossary_clean(entry["description"], f"plugin.json userConfig.{key}.description")

    def test_marketplace_json_glossary_conformance(self):
        marketplace_data = json.loads(
            (REPO_ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8")
        )
        _assert_glossary_clean(
            marketplace_data["metadata"]["description"],
            "marketplace.json metadata.description",
        )
        for idx, plugin_entry in enumerate(marketplace_data.get("plugins", [])):
            _assert_glossary_clean(
                plugin_entry["description"],
                f"marketplace.json plugins[{idx}].description",
            )


class TestClaudeSkillsTerminology:
    """Verify inline Skills structure, MCP tool/resource accuracy, and GLOSSARY.md compliance."""

    EXPECTED_SKILLS = ("generate-notes", "meeting-chat", "export-obsidian")

    def test_no_custom_subagents_in_v1(self):
        agents_dir = REPO_ROOT / "agents"
        assert not agents_dir.exists() or not any(agents_dir.iterdir())

    @pytest.mark.parametrize("skill_name", EXPECTED_SKILLS)
    def test_skill_frontmatter_inline_and_scoped_tools(self, skill_name: str):
        import meeting_notes.mcp_server as mcp_server

        skill_path = REPO_ROOT / "skills" / skill_name / "SKILL.md"
        assert skill_path.is_file(), f"Missing Skill file: {skill_path}"

        fm, body = _parse_skill_frontmatter(skill_path.read_text(encoding="utf-8"), skill_path)
        assert fm.get("name") == skill_name
        assert str(fm.get("description") or "").strip()
        assert str(fm.get("argument-hint") or "").strip()
        assert fm.get("context") != "fork", f"{skill_name} must run inline (no context: fork)"

        allowed_tools = fm.get("allowed-tools")
        assert isinstance(allowed_tools, list) and allowed_tools, (
            f"{skill_name} must declare a non-empty allowed-tools list"
        )
        prefix = "mcp__plugin_meeting-notes-helper_meeting-notes-helper__"
        for tool_name in allowed_tools:
            assert "*" not in tool_name, f"Wildcard tool not allowed in {skill_name}: {tool_name}"
            if tool_name.startswith(prefix):
                raw_tool = tool_name[len(prefix) :]
                assert hasattr(mcp_server, raw_tool), (
                    f"{skill_name} references unknown MCP tool {raw_tool!r}"
                )

        if skill_name == "generate-notes":
            assert fm.get("argument-hint") == "[recording-or-transcript-path] [notes-style]"
            assert "ReadMcpResourceTool" in allowed_tools
            assert f"{prefix}recommend_capture_settings" in allowed_tools
            assert f"{prefix}generate_meeting_notes" in allowed_tools
            assert "meeting-notes://config/status" in body
        elif skill_name == "meeting-chat":
            assert fm.get("argument-hint") == "[question]"
            assert "Read" in allowed_tools
            assert f"{prefix}get_meeting_evidence" in allowed_tools
            assert f"{prefix}get_latest_meeting_minutes" in allowed_tools
            assert f"{prefix}get_meeting_minutes" in allowed_tools
        elif skill_name == "export-obsidian":
            assert fm.get("argument-hint") == "[minutes-file] [vault-path]"
            assert f"{prefix}prepare_obsidian_export" in allowed_tools
            assert f"{prefix}export_to_obsidian" in allowed_tools

    @pytest.mark.parametrize("skill_name", EXPECTED_SKILLS)
    def test_skill_glossary_conformance(self, skill_name: str):
        skill_path = REPO_ROOT / "skills" / skill_name / "SKILL.md"
        fm, body = _parse_skill_frontmatter(skill_path.read_text(encoding="utf-8"), skill_path)

        _assert_glossary_clean(
            str(fm.get("description") or ""),
            f"skills/{skill_name}/SKILL.md description",
            allow_skill_identifiers=True,
        )
        _assert_glossary_clean(
            str(fm.get("argument-hint") or ""),
            f"skills/{skill_name}/SKILL.md argument-hint",
            allow_skill_identifiers=True,
        )
        _assert_glossary_clean(
            body,
            f"skills/{skill_name}/SKILL.md body",
            allow_skill_identifiers=True,
        )

        full_text = f"{fm.get('description', '')}\n{body}"
        if skill_name == "generate-notes":
            for term in ("Meeting Notes Helper", "Recording", "Transcript", "Meeting Notes", "Notes Style", "Provider"):
                assert term in full_text
        elif skill_name == "meeting-chat":
            for term in ("Meeting Chat", "Meeting Notes", "Transcript", "Screenshot"):
                assert term in full_text
        elif skill_name == "export-obsidian":
            for term in ("Meeting Notes", "Screenshot", "Meeting Chat"):
                assert term in full_text
