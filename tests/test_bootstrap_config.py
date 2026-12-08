"""Tests for runtime isolation (`MEETING_NOTES_DATA_DIR`), config precedence,
secret masking, and default Obsidian vault fallback.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

import meeting_notes.bootstrap as bootstrap
import meeting_notes.mcp_server as mcp_server
from meeting_notes.llm import LLMService
from meeting_notes.notes import NotesService
from meeting_notes.pipeline import PipelineService
from meeting_notes.video import VideoService
from tests.conftest import CANNED_NOTES, FakeLLMService


def _clear_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear all Provider, Gemini, Obsidian, and data-dir env vars."""
    for key in (
        "MEETING_NOTES_DATA_DIR",
        "CLAUDE_PLUGIN_OPTION_LLM_BASE_URL",
        "CLAUDE_PLUGIN_OPTION_LLM_API_KEY",
        "CLAUDE_PLUGIN_OPTION_LLM_MODEL",
        "CLAUDE_PLUGIN_OPTION_GEMINI_API_KEY",
        "CLAUDE_PLUGIN_OPTION_OBSIDIAN_VAULT_PATH",
        "LLM_BASE_URL",
        "OPENAI_BASE_URL",
        "LLM_API_KEY",
        "OPENAI_API_KEY",
        "LLM_MODEL",
        "LLM_REASONING_EFFORT",
        "LLM_TRANSCRIBE_API_KEY",
        "LLM_TRANSCRIBE_BASE_URL",
        "LLM_TRANSCRIBE_MODEL",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "LLM_OBSIDIAN_VAULT_PATH",
    ):
        monkeypatch.delenv(key, raising=False)


class _IsolatedFakeVideoService(VideoService):
    """Fake VideoService that writes transcripts into bootstrap.transcripts_dir()."""

    def transcribe_video_chunked(self, video_path: str, **kwargs):  # type: ignore[override]
        video = Path(video_path)
        tx_dir = bootstrap.transcripts_dir()
        tx_dir.mkdir(parents=True, exist_ok=True)
        transcript_path = tx_dir / f"{video.stem}.transcript.txt"
        transcript_plain_path = tx_dir / f"{video.stem}.full.txt"
        manifest_path = tx_dir / f"{video.stem}.manifest.json"
        text = "[Chunk 1]\nIsolated transcript text.\n"
        transcript_path.write_text(text, encoding="utf-8")
        transcript_plain_path.write_text(text, encoding="utf-8")
        manifest_path.write_text('{"coverage_ratio": 1.0}', encoding="utf-8")
        return {
            "transcript_text": text,
            "transcript_path": str(transcript_path),
            "transcript_plain_path": str(transcript_plain_path),
            "manifest_path": str(manifest_path),
            "manifest": {"coverage_ratio": 1.0, "status": "ok", "actual_chunks": 1},
        }


# ===================================================================
# Path & .env isolation
# ===================================================================


class TestDataDirAndDotenvIsolation:
    def test_standalone_paths_when_data_dir_unset_or_blank(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _clear_config_env(monkeypatch)
        monkeypatch.chdir(tmp_path)

        assert bootstrap.data_dir() is None
        assert bootstrap.artifacts_root() == tmp_path / "artifacts"
        assert bootstrap.uploads_dir() == tmp_path / "artifacts" / "uploads"
        assert bootstrap.transcripts_dir() == tmp_path / "artifacts" / "transcripts"
        assert bootstrap.minutes_dir() == tmp_path / "artifacts" / "meeting_minutes"
        assert bootstrap.html_output_dir() == Path(tempfile.gettempdir())
        assert bootstrap.dotenv_path() == tmp_path / ".env"

        monkeypatch.setenv("MEETING_NOTES_DATA_DIR", "   ")
        assert bootstrap.data_dir() is None
        assert bootstrap.artifacts_root() == tmp_path / "artifacts"
        assert bootstrap.html_output_dir() == Path(tempfile.gettempdir())

    def test_isolated_paths_when_data_dir_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _clear_config_env(monkeypatch)
        workspace = tmp_path / "workspace"
        data_root = tmp_path / "plugin_data"
        workspace.mkdir()
        monkeypatch.chdir(workspace)
        monkeypatch.setenv("MEETING_NOTES_DATA_DIR", str(data_root))

        assert bootstrap.data_dir() == data_root
        assert bootstrap.artifacts_root() == data_root / "artifacts"
        assert bootstrap.uploads_dir() == data_root / "artifacts" / "uploads"
        assert bootstrap.transcripts_dir() == data_root / "artifacts" / "transcripts"
        assert bootstrap.minutes_dir() == data_root / "artifacts" / "meeting_minutes"
        assert bootstrap.html_output_dir() == data_root / "artifacts" / "html"
        assert bootstrap.dotenv_path() == data_root / ".env"

    def test_setup_runtime_environment_isolates_dotenv(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _clear_config_env(monkeypatch)
        workspace = tmp_path / "workspace"
        data_root = tmp_path / "plugin_data"
        workspace.mkdir()
        data_root.mkdir()
        monkeypatch.chdir(workspace)

        (workspace / ".env").write_text(
            "LLM_MODEL=cwd-dotenv-model\nLLM_API_KEY=cwd-dotenv-key\n",
            encoding="utf-8",
        )
        (data_root / ".env").write_text(
            "LLM_MODEL=data-dotenv-model\n",
            encoding="utf-8",
        )

        # With MEETING_NOTES_DATA_DIR set, only <data_root>/.env is read.
        monkeypatch.setenv("MEETING_NOTES_DATA_DIR", str(data_root))
        bootstrap.setup_runtime_environment()

        assert bootstrap.env_first("LLM_MODEL") == "data-dotenv-model"
        assert bootstrap.env_first("LLM_API_KEY") == ""

        # Switching back to standalone mode reads cwd/.env without overriding existing vars.
        monkeypatch.delenv("MEETING_NOTES_DATA_DIR", raising=False)
        monkeypatch.delenv("LLM_MODEL", raising=False)
        bootstrap.setup_runtime_environment()

        assert bootstrap.env_first("LLM_MODEL") == "cwd-dotenv-model"
        assert bootstrap.env_first("LLM_API_KEY") == "cwd-dotenv-key"


# ===================================================================
# Strict configuration precedence & secret masking
# ===================================================================


class TestConfigurationPrecedence:
    def test_proxy_defaults_precedence_userconfig_beats_shell_and_dotenv(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _clear_config_env(monkeypatch)
        data_root = tmp_path / "plugin_data"
        data_root.mkdir()
        (data_root / ".env").write_text(
            "\n".join(
                [
                    "LLM_BASE_URL=https://dotenv.example/v1",
                    "LLM_API_KEY=sk-dotenv-secret-1234",
                    "LLM_MODEL=dotenv-model",
                    "GEMINI_API_KEY=AIza-dotenv-gemini-9999",
                    f"LLM_OBSIDIAN_VAULT_PATH={tmp_path / 'dotenv_vault'}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("MEETING_NOTES_DATA_DIR", str(data_root))
        bootstrap.setup_runtime_environment()

        # 1. Data-dir .env acts as lowest-precedence fallback.
        defaults_env = bootstrap.ProxyDefaults.from_env()
        assert defaults_env.base_url == "https://dotenv.example/v1"
        assert defaults_env.api_key == "sk-dotenv-secret-1234"
        assert defaults_env.model == "dotenv-model"
        assert defaults_env.gemini_api_key == "AIza-dotenv-gemini-9999"
        assert defaults_env.obsidian_vault_path == str(tmp_path / "dotenv_vault")

        # 2. Shell env beats .env (tested via OPENAI_* and LLM_* shell overrides).
        monkeypatch.setenv("OPENAI_BASE_URL", "https://openai-shell.example/v1")
        monkeypatch.setenv("LLM_BASE_URL", "https://llm-shell.example/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-shell-5678")
        monkeypatch.setenv("LLM_API_KEY", "sk-llm-shell-9012")
        monkeypatch.setenv("LLM_MODEL", "shell-model")
        monkeypatch.setenv("GOOGLE_API_KEY", "AIza-google-shell")
        monkeypatch.setenv("GEMINI_API_KEY", "AIza-gemini-shell")
        monkeypatch.setenv("LLM_OBSIDIAN_VAULT_PATH", str(tmp_path / "shell_vault"))

        defaults_shell = bootstrap.ProxyDefaults.from_env()
        assert defaults_shell.base_url == "https://llm-shell.example/v1"
        assert defaults_shell.api_key == "sk-llm-shell-9012"
        assert defaults_shell.model == "shell-model"
        assert defaults_shell.gemini_api_key == "AIza-gemini-shell"
        assert defaults_shell.obsidian_vault_path == str(tmp_path / "shell_vault")

        # 3. CLAUDE_PLUGIN_OPTION_* (userConfig) beats shell env and .env.
        monkeypatch.setenv(
            "CLAUDE_PLUGIN_OPTION_LLM_BASE_URL", "https://userconfig.example/v1"
        )
        monkeypatch.setenv(
            "CLAUDE_PLUGIN_OPTION_LLM_API_KEY", "sk-userconfig-secret-abcd"
        )
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_LLM_MODEL", "userconfig-model")
        monkeypatch.setenv(
            "CLAUDE_PLUGIN_OPTION_GEMINI_API_KEY", "AIza-userconfig-gemini-efgh"
        )
        monkeypatch.setenv(
            "CLAUDE_PLUGIN_OPTION_OBSIDIAN_VAULT_PATH",
            str(tmp_path / "userconfig_vault"),
        )

        defaults_uc = bootstrap.ProxyDefaults.from_env()
        assert defaults_uc.base_url == "https://userconfig.example/v1"
        assert defaults_uc.api_key == "sk-userconfig-secret-abcd"
        assert defaults_uc.model == "userconfig-model"
        assert defaults_uc.gemini_api_key == "AIza-userconfig-gemini-efgh"
        assert defaults_uc.obsidian_vault_path == str(tmp_path / "userconfig_vault")

        # 4. Explicit MCP arguments beat CLAUDE_PLUGIN_OPTION_*.
        resolved = mcp_server._resolve_llm_params(
            base_url="https://explicit.example/v1",
            api_key="sk-explicit-key",
            model="explicit-model",
        )
        assert resolved == {
            "base_url": "https://explicit.example/v1",
            "api_key": "sk-explicit-key",
            "model": "explicit-model",
        }

    def test_blank_userconfig_options_fall_through_to_shell_env(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        _clear_config_env(monkeypatch)
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_LLM_BASE_URL", "   ")
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_LLM_API_KEY", "")
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_LLM_MODEL", " ")
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_GEMINI_API_KEY", "  ")
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_OBSIDIAN_VAULT_PATH", "")

        monkeypatch.setenv("LLM_BASE_URL", "https://shell.example/v1")
        monkeypatch.setenv("LLM_API_KEY", "sk-shell-12345678")
        monkeypatch.setenv("LLM_MODEL", "shell-gpt")
        monkeypatch.setenv("GEMINI_API_KEY", "AIza-shell-12345678")
        monkeypatch.setenv("LLM_OBSIDIAN_VAULT_PATH", "/tmp/shell-vault")

        defaults = bootstrap.ProxyDefaults.from_env()
        assert defaults.base_url == "https://shell.example/v1"
        assert defaults.api_key == "sk-shell-12345678"
        assert defaults.model == "shell-gpt"
        assert defaults.gemini_api_key == "AIza-shell-12345678"
        assert defaults.obsidian_vault_path == "/tmp/shell-vault"

    def test_status_markdown_masks_all_secrets_and_reports_sources(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _clear_config_env(monkeypatch)
        monkeypatch.setenv("MEETING_NOTES_DATA_DIR", str(tmp_path / "pdata"))
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_LLM_BASE_URL", "https://uc.example/v1")
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_LLM_API_KEY", "sk-supersecret-9876")
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_LLM_MODEL", "uc-model")
        monkeypatch.setenv(
            "CLAUDE_PLUGIN_OPTION_GEMINI_API_KEY", "AIzaSuperSecretGemini4321"
        )
        monkeypatch.setenv(
            "CLAUDE_PLUGIN_OPTION_OBSIDIAN_VAULT_PATH", str(tmp_path / "vault")
        )

        status = mcp_server.resource_config_status()

        assert "sk-supersecret-9876" not in status
        assert "AIzaSuperSecretGemini4321" not in status
        assert "sk-s...9876" in status
        assert "AIza...4321" in status
        assert "source: CLAUDE_PLUGIN_OPTION_LLM_BASE_URL" in status
        assert "source: CLAUDE_PLUGIN_OPTION_LLM_API_KEY" in status
        assert "source: CLAUDE_PLUGIN_OPTION_LLM_MODEL" in status
        assert "source: CLAUDE_PLUGIN_OPTION_GEMINI_API_KEY" in status
        assert "source: CLAUDE_PLUGIN_OPTION_OBSIDIAN_VAULT_PATH" in status
        assert str(tmp_path / "pdata" / "artifacts") in status
        assert "mode: MEETING_NOTES_DATA_DIR" in status


class TestVideoTranscriptionKeyAndPathIsolation:
    def test_build_gemini_client_respects_userconfig_precedence(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        _clear_config_env(monkeypatch)
        vs = VideoService(LLMService())
        captured: list[str | None] = []

        class FakeGenAIClient:
            def __init__(self, api_key=None):
                captured.append(api_key)

        monkeypatch.setattr("google.genai.Client", FakeGenAIClient)
        monkeypatch.setenv("GOOGLE_API_KEY", "google-key")
        monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")
        monkeypatch.setenv("LLM_TRANSCRIBE_API_KEY", "transcribe-key")
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_GEMINI_API_KEY", "userconfig-gemini-key")

        # 1. Explicit api_key beats CLAUDE_PLUGIN_OPTION_GEMINI_API_KEY
        vs.build_gemini_client(api_key="explicit-gemini-key")
        assert captured[-1] == "explicit-gemini-key"

        # 2. CLAUDE_PLUGIN_OPTION_GEMINI_API_KEY beats LLM_TRANSCRIBE_API_KEY / GEMINI_API_KEY
        vs.build_gemini_client()
        assert captured[-1] == "userconfig-gemini-key"

    def test_transcribe_video_chunked_isolates_transcripts_and_uses_userconfig_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _clear_config_env(monkeypatch)
        workspace = tmp_path / "workspace"
        data_root = tmp_path / "plugin_data"
        workspace.mkdir()
        monkeypatch.chdir(workspace)
        monkeypatch.setenv("MEETING_NOTES_DATA_DIR", str(data_root))
        monkeypatch.setenv("GEMINI_API_KEY", "shell-gemini-key")
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_GEMINI_API_KEY", "uc-gemini-key")

        video_file = tmp_path / "demo.mp4"
        video_file.write_bytes(b"fake-video")

        vs = VideoService(LLMService())
        monkeypatch.setattr(
            vs,
            "get_video_info",
            lambda _path: {
                "duration": 20.0,
                "duration_str": "0:20",
                "fps": 25,
                "resolution": "1280x720",
                "size_mb": 0.1,
                "filename": "demo.mp4",
            },
        )
        monkeypatch.setattr(vs, "resolve_ffmpeg_binary", lambda: "/usr/bin/ffmpeg")

        def fake_run(cmd, capture_output=False, text=False):
            Path(cmd[-1]).write_bytes(b"mp3")

            class Result:
                returncode = 0
                stderr = ""

            return Result()

        monkeypatch.setattr("meeting_notes.video.subprocess.run", fake_run)

        captured_keys: list[str | None] = []

        class FakeClient:
            class files:
                @staticmethod
                def upload(*, file):
                    class U:
                        name = "files/1"

                    return U()

                @staticmethod
                def delete(*, name):
                    pass

            class interactions:
                @staticmethod
                def create(**kwargs):
                    class Resp:
                        output_text = "Hello isolated transcript"

                    return Resp()

        monkeypatch.setattr(
            vs,
            "build_gemini_client",
            lambda api_key=None: (captured_keys.append(api_key), FakeClient())[1],
        )

        tx = vs.transcribe_video_chunked(
            str(video_file),
            api_key="sk-chat-key",
            transcribe_model="gemini-3.5-transcribe",
        )

        assert captured_keys == ["uc-gemini-key"]
        tx_path = Path(tx["transcript_path"])
        assert tx_path.is_file()
        assert tx_path.parent == data_root / "artifacts" / "transcripts"
        assert not (workspace / "artifacts").exists()


# ===================================================================
# Pipeline & MCP artifact isolation + optional vault_path fallback
# ===================================================================


class TestPipelineAndMcpIsolation:
    def test_pipeline_recording_and_mcp_read_isolated_under_data_dir(
        self, tmp_path: Path, synthetic_video: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _clear_config_env(monkeypatch)
        workspace = tmp_path / "clean_repo"
        data_root = tmp_path / "plugin_data"
        workspace.mkdir()
        monkeypatch.chdir(workspace)
        monkeypatch.setenv("MEETING_NOTES_DATA_DIR", str(data_root))

        llm = FakeLLMService(reply=CANNED_NOTES)
        video = _IsolatedFakeVideoService(llm)
        notes = NotesService()
        pipeline = PipelineService(llm, video, notes)

        thumbs, md, html, html_path = pipeline.run_pipeline(
            video_file=str(synthetic_video),
            base_url="http://localhost:4000",
            api_key="test-key",
            model="gpt-4o",
            interval_seconds=2,
            max_frames=2,
            notes_style="Executive Summary",
            output_language="English",
        )

        assert len(thumbs) == 2
        assert "The team agreed to ship" in md
        assert "<html" in html.lower()

        # Nothing written under cwd/artifacts!
        assert not (workspace / "artifacts").exists()

        # Everything isolated under <MEETING_NOTES_DATA_DIR>/artifacts/
        artifacts = data_root / "artifacts"
        assert Path(html_path).parent == artifacts / "html"
        assert Path(html_path).is_file()
        staged_uploads = list(
            (artifacts / "uploads").glob(f"{synthetic_video.stem}_*{synthetic_video.suffix}")
        )
        assert len(staged_uploads) == 1
        assert (artifacts / "uploads" / ".upload_index.json").is_file()
        staged_stem = staged_uploads[0].stem
        assert (artifacts / "transcripts" / f"{staged_stem}.transcript.txt").is_file()
        expected_minutes = artifacts / "meeting_minutes" / f"{staged_stem}.minutes.md"
        assert expected_minutes.is_file()

        # MCP listing / reading tools also read from isolated minutes_dir
        listed = json.loads(mcp_server.list_meeting_minutes())
        assert [item["name"] for item in listed] == [expected_minutes.name]
        assert "The team agreed to ship" in mcp_server.get_latest_meeting_minutes()

    def test_pipeline_standalone_writes_html_to_tempdir_and_artifacts_to_cwd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _clear_config_env(monkeypatch)
        workspace = tmp_path / "standalone_repo"
        workspace.mkdir()
        monkeypatch.chdir(workspace)

        transcript = tmp_path / "standup.txt"
        transcript.write_text("Alice: We shipped the release.", encoding="utf-8")

        llm = FakeLLMService(reply="## Summary\nWe shipped the release.")
        video = _IsolatedFakeVideoService(llm)
        pipeline = PipelineService(llm, video, NotesService())

        _thumbs, _md, _html, html_path = pipeline.run_pipeline(
            video_file=None,
            transcript_file=str(transcript),
            base_url="http://localhost:4000",
            api_key="test-key",
            model="gpt-4o",
            interval_seconds=30,
            max_frames=8,
            notes_style="Executive Summary",
            output_language="English",
        )

        assert Path(html_path).parent == Path(tempfile.gettempdir())
        assert Path(html_path).is_file()
        assert (workspace / "artifacts" / "meeting_minutes" / "standup.minutes.md").is_file()


class TestObsidianDefaultVaultFallback:
    def test_pipeline_obsidian_fallback_and_precedence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _clear_config_env(monkeypatch)
        llm = FakeLLMService()
        pipeline = PipelineService(llm, VideoService(llm), NotesService())

        # 1. Neither vault_path nor default configured -> ValueError before Provider call
        with pytest.raises(ValueError, match="Obsidian vault"):
            pipeline.prepare_obsidian_export(
                notes_markdown="# Weekly Sync\nBody.",
                source_stem="weekly",
                base_url="http://localhost:4000",
                api_key="k",
                model="gpt-4o",
            )
        assert llm.calls == []

        # 2. LLM_OBSIDIAN_VAULT_PATH acts as fallback when vault_path omitted/blank
        shell_vault = tmp_path / "shell_vault"
        shell_vault.mkdir()
        monkeypatch.setenv("LLM_OBSIDIAN_VAULT_PATH", str(shell_vault))

        prep_shell = pipeline.prepare_obsidian_export(
            "   ",
            notes_markdown="# Shell Vault Sync\nBody.",
            export_date="2026-12-07",
        )
        assert prep_shell["vault_path"] == str(shell_vault)

        # 3. CLAUDE_PLUGIN_OPTION_OBSIDIAN_VAULT_PATH beats LLM_OBSIDIAN_VAULT_PATH
        uc_vault = tmp_path / "uc_vault"
        uc_vault.mkdir()
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_OBSIDIAN_VAULT_PATH", str(uc_vault))

        prep_uc = pipeline.prepare_obsidian_export(
            notes_markdown="# Plugin Vault Sync\nBody.",
            export_date="2026-12-07",
        )
        assert prep_uc["vault_path"] == str(uc_vault)

        # 4. export_to_obsidian direct call without prepared also falls back cleanly
        direct_res = pipeline.export_to_obsidian(
            notes_markdown="# Direct Export\nBody.",
            export_date="2026-12-07",
        )
        assert direct_res["status"] == "exported"
        assert direct_res["vault_path"] == str(uc_vault)
        assert Path(direct_res["notes_path"]).is_file()

        # 5. Explicit vault_path overrides userConfig and shell env
        explicit_vault = tmp_path / "explicit_vault"
        explicit_vault.mkdir()
        prep_explicit = pipeline.prepare_obsidian_export(
            vault_path=str(explicit_vault),
            notes_markdown="# Explicit Vault Sync\nBody.",
            export_date="2026-12-07",
        )
        assert prep_explicit["vault_path"] == str(explicit_vault)

    def test_mcp_obsidian_tools_optional_vault_path_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _clear_config_env(monkeypatch)
        llm = FakeLLMService()
        pipeline = PipelineService(llm, VideoService(llm), NotesService())
        monkeypatch.setattr(mcp_server, "_pipeline", pipeline)
        monkeypatch.setattr(mcp_server, "_llm", llm)

        # Missing both vault_path and default env -> returns Error without writing
        err_prep = mcp_server.prepare_obsidian_export(notes_markdown="# Title\nBody.")
        err_exp = mcp_server.export_to_obsidian(notes_markdown="# Title\nBody.")
        assert err_prep.startswith("Error:")
        assert err_exp.startswith("Error:")

        # Configured userConfig vault path is used when vault_path is omitted or blank
        uc_vault = tmp_path / "mcp_uc_vault"
        uc_vault.mkdir()
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_OBSIDIAN_VAULT_PATH", str(uc_vault))

        with patch("mcp_server._resolve_llm_params", return_value={"base_url": "", "api_key": "", "model": ""}):
            prep_payload = json.loads(
                mcp_server.prepare_obsidian_export(
                    notes_markdown="# MCP Default Vault\nBody.",
                    export_date="2026-12-07",
                )
            )
            assert prep_payload["vault_path"] == str(uc_vault)

            exp_payload = json.loads(
                mcp_server.export_to_obsidian(
                    vault_path="  ",
                    notes_markdown="# MCP Default Vault\nBody.",
                    export_date="2026-12-07",
                )
            )
            assert exp_payload["status"] == "exported"
            assert exp_payload["vault_path"] == str(uc_vault)
            assert Path(exp_payload["notes_path"]).is_file()
