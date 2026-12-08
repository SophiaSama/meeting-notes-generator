"""Tests for the Claude Code plugin manifests, hooks, and MCP launcher."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_JSON_PATH = REPO_ROOT / ".claude-plugin" / "plugin.json"
MARKETPLACE_JSON_PATH = REPO_ROOT / ".claude-plugin" / "marketplace.json"
MCP_JSON_PATH = REPO_ROOT / ".mcp.json"
HOOKS_JSON_PATH = REPO_ROOT / "hooks" / "hooks.json"
SESSION_START_SH = REPO_ROOT / "hooks" / "session-start.sh"
RUN_MCP_SH = REPO_ROOT / "hooks" / "run-mcp.sh"

# Forbidden terms from GLOSSARY.md that must not appear in user-facing labels/copy.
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


def _assert_glossary_clean(text: str, location: str) -> None:
    lowered = text.lower()
    for pattern in FORBIDDEN_GLOSSARY_PATTERNS:
        assert not re.search(pattern, lowered), (
            f"Forbidden GLOSSARY.md pattern {pattern!r} found in {location}: {text!r}"
        )


def _build_isolated_bin(tmp_path: Path, fake_uv_body: str | None = None) -> Path:
    """Create a minimal PATH directory with POSIX tools and an optional fake uv."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for tool in ("sh", "dirname", "mkdir", "tr", "awk", "shasum", "sha256sum", "openssl", "cat", "printf", "chmod"):
        resolved = shutil.which(tool)
        if resolved:
            target = bin_dir / tool
            if not target.exists():
                target.symlink_to(resolved)
    if fake_uv_body is not None:
        uv_path = bin_dir / "uv"
        uv_path.write_text(fake_uv_body, encoding="utf-8")
        uv_path.chmod(0o755)
    return bin_dir


def _setup_plugin_fixture(tmp_path: Path, lock_content: str = "version = 1\n") -> tuple[Path, Path]:
    plugin_root = tmp_path / "plugin_root"
    plugin_data = tmp_path / "plugin_data"
    plugin_root.mkdir(parents=True, exist_ok=True)
    plugin_data.mkdir(parents=True, exist_ok=True)
    (plugin_root / "uv.lock").write_text(lock_content, encoding="utf-8")
    return plugin_root, plugin_data


class TestPluginManifestsAndGlossary:
    """Verify manifest schemas, cross-references, portability, and GLOSSARY terms."""

    def test_plugin_json_schema_and_user_config(self):
        data = json.loads(PLUGIN_JSON_PATH.read_text(encoding="utf-8"))
        assert data["name"] == "meeting-notes-helper"
        assert "Meeting Notes Helper" in data["description"]
        assert data["version"] == "0.1.0"
        assert data["license"] == "MIT"
        assert data["repository"] == "https://github.com/SophiaSama/meeting-notes-generator"
        assert isinstance(data["author"], dict) and data["author"].get("name")

        user_config = data["userConfig"]
        expected_keys = {
            "llm_base_url": False,
            "llm_api_key": True,
            "llm_model": False,
            "gemini_api_key": True,
            "obsidian_vault_path": False,
        }
        assert set(user_config.keys()) == set(expected_keys.keys())
        for key, expected_sensitive in expected_keys.items():
            entry = user_config[key]
            assert entry["type"] == "string"
            assert entry["title"]
            assert entry["description"]
            assert bool(entry.get("sensitive", False)) is expected_sensitive
            _assert_glossary_clean(entry["title"], f"plugin.json userConfig.{key}.title")
            _assert_glossary_clean(entry["description"], f"plugin.json userConfig.{key}.description")

        _assert_glossary_clean(data["description"], "plugin.json description")
        for kw in data.get("keywords", []):
            _assert_glossary_clean(kw, "plugin.json keywords")

    def test_marketplace_json_references_root_without_traversal(self):
        data = json.loads(MARKETPLACE_JSON_PATH.read_text(encoding="utf-8"))
        plugin_meta = json.loads(PLUGIN_JSON_PATH.read_text(encoding="utf-8"))
        assert data["name"] == "meeting-notes-helper"
        assert data["owner"]["name"]
        plugins = data["plugins"]
        assert len(plugins) == 1
        entry = plugins[0]
        assert entry["name"] == plugin_meta["name"]
        assert entry["version"] == plugin_meta["version"]
        assert entry["source"] == "./"
        assert ".." not in entry["source"]
        _assert_glossary_clean(entry["description"], "marketplace.json plugins[0].description")

    def test_mcp_json_uses_plugin_env_vars_and_launcher(self):
        data = json.loads(MCP_JSON_PATH.read_text(encoding="utf-8"))
        servers = data["mcpServers"]
        assert "meeting-notes-helper" in servers
        srv = servers["meeting-notes-helper"]
        assert srv["type"] == "stdio"
        assert srv["command"] == "${CLAUDE_PLUGIN_ROOT}/hooks/run-mcp.sh"
        assert srv["env"]["MEETING_NOTES_DATA_DIR"] == "${CLAUDE_PLUGIN_DATA}"

    def test_hooks_json_registers_session_start(self):
        data = json.loads(HOOKS_JSON_PATH.read_text(encoding="utf-8"))
        _assert_glossary_clean(data.get("description", ""), "hooks.json description")
        session_start = data["hooks"]["SessionStart"]
        assert any(
            entry.get("matcher") == "startup"
            and any(
                h.get("type") == "command"
                and "${CLAUDE_PLUGIN_ROOT}/hooks/session-start.sh" in h.get("command", "")
                for h in entry.get("hooks", [])
            )
            for entry in session_start
        )

    def test_no_hardcoded_local_paths_in_bundle_files(self):
        bundle_files = [
            PLUGIN_JSON_PATH,
            MARKETPLACE_JSON_PATH,
            MCP_JSON_PATH,
            HOOKS_JSON_PATH,
            SESSION_START_SH,
            RUN_MCP_SH,
        ]
        for path in bundle_files:
            content = path.read_text(encoding="utf-8")
            assert "/Users/" not in content, f"Hardcoded macOS user path in {path}"
            assert "/home/" not in content, f"Hardcoded Linux user path in {path}"
            assert "C:\\" not in content, f"Hardcoded Windows path in {path}"

    def test_hook_scripts_are_executable_and_pass_sh_syntax(self):
        for script in (SESSION_START_SH, RUN_MCP_SH):
            mode = script.stat().st_mode
            assert mode & stat.S_IXUSR, f"{script} must be executable"
            res = subprocess.run(["sh", "-n", str(script)], capture_output=True, text=True, check=False)
            assert res.returncode == 0, f"sh -n failed for {script}: {res.stderr}"


class TestHookSubprocessBehavior:
    """Isolated subprocess tests for session-start.sh and run-mcp.sh."""

    def test_missing_uv_behavior(self, tmp_path: Path):
        plugin_root, plugin_data = _setup_plugin_fixture(tmp_path)
        bin_dir = _build_isolated_bin(tmp_path, fake_uv_body=None)
        env = {
            "PATH": str(bin_dir),
            "CLAUDE_PLUGIN_ROOT": str(plugin_root),
            "CLAUDE_PLUGIN_DATA": str(plugin_data),
        }

        ss_res = subprocess.run(
            ["sh", str(SESSION_START_SH)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ss_res.returncode == 0
        assert "uv" in (ss_res.stdout + ss_res.stderr).lower()
        assert not (plugin_data / "venv" / ".lock-hash").exists()

        mcp_res = subprocess.run(
            ["sh", str(RUN_MCP_SH)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert mcp_res.returncode != 0
        assert mcp_res.stdout == ""
        assert "uv" in mcp_res.stderr.lower()

    def test_lockfile_hash_provisioning_and_cache_hit(self, tmp_path: Path):
        lock_content = "version = 1\npackage = 'demo'\n"
        plugin_root, plugin_data = _setup_plugin_fixture(tmp_path, lock_content=lock_content)
        call_log = tmp_path / "uv_calls.log"
        fake_uv = f"""#!/bin/sh
printf '%s|%s\\n' "${{UV_PROJECT_ENVIRONMENT:-}}" "$*" >> "{call_log}"
printf 'uv sync noisy stdout\\n'
mkdir -p "${{UV_PROJECT_ENVIRONMENT}}/bin"
cat << 'EOF' > "${{UV_PROJECT_ENVIRONMENT}}/bin/meeting-notes-mcp"
#!/bin/sh
printf '{{"ok": true, "args": "%s"}}\\n' "$*"
EOF
chmod +x "${{UV_PROJECT_ENVIRONMENT}}/bin/meeting-notes-mcp"
exit 0
"""
        bin_dir = _build_isolated_bin(tmp_path, fake_uv_body=fake_uv)
        env = {
            "PATH": str(bin_dir),
            "CLAUDE_PLUGIN_ROOT": str(plugin_root),
            "CLAUDE_PLUGIN_DATA": str(plugin_data),
        }

        # Cold start via session-start.sh runs uv sync and writes .lock-hash
        first = subprocess.run(["sh", str(SESSION_START_SH)], env=env, capture_output=True, text=True, check=False)
        assert first.returncode == 0, first.stderr
        expected_hash = hashlib.sha256(lock_content.encode("utf-8")).hexdigest()
        hash_file = plugin_data / "venv" / ".lock-hash"
        assert hash_file.read_text(encoding="utf-8").strip() == expected_hash
        calls = call_log.read_text(encoding="utf-8").splitlines()
        assert len(calls) == 1
        assert calls[0] == f"{plugin_data / 'venv'}|sync --frozen --no-dev --project {plugin_root}"

        # Warm session-start.sh skips uv sync completely
        second = subprocess.run(["sh", str(SESSION_START_SH)], env=env, capture_output=True, text=True, check=False)
        assert second.returncode == 0
        assert len(call_log.read_text(encoding="utf-8").splitlines()) == 1

        # Warm run-mcp.sh skips uv sync and execs meeting-notes-mcp with forwarded args
        mcp_run = subprocess.run(
            ["sh", str(RUN_MCP_SH), "--transport", "stdio"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert mcp_run.returncode == 0, mcp_run.stderr
        assert len(call_log.read_text(encoding="utf-8").splitlines()) == 1
        assert json.loads(mcp_run.stdout.strip()) == {"ok": True, "args": "--transport stdio"}

        # Lockfile update invalidates hash and triggers re-sync in run-mcp.sh without stdout corruption
        new_lock = "version = 2\n"
        (plugin_root / "uv.lock").write_text(new_lock, encoding="utf-8")
        mcp_resync = subprocess.run(
            ["sh", str(RUN_MCP_SH), "--resynced"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert mcp_resync.returncode == 0, mcp_resync.stderr
        assert len(call_log.read_text(encoding="utf-8").splitlines()) == 2
        assert "uv sync noisy stdout" in mcp_resync.stderr
        assert "uv sync noisy stdout" not in mcp_resync.stdout
        assert json.loads(mcp_resync.stdout.strip()) == {"ok": True, "args": "--resynced"}
        assert hash_file.read_text(encoding="utf-8").strip() == hashlib.sha256(new_lock.encode("utf-8")).hexdigest()

    def test_uv_sync_failure_handling(self, tmp_path: Path):
        plugin_root, plugin_data = _setup_plugin_fixture(tmp_path)
        fake_uv = """#!/bin/sh
printf 'simulated stdout noise\\n'
printf 'simulated network failure\\n' >&2
exit 1
"""
        bin_dir = _build_isolated_bin(tmp_path, fake_uv_body=fake_uv)
        env = {
            "PATH": str(bin_dir),
            "CLAUDE_PLUGIN_ROOT": str(plugin_root),
            "CLAUDE_PLUGIN_DATA": str(plugin_data),
        }

        ss_res = subprocess.run(["sh", str(SESSION_START_SH)], env=env, capture_output=True, text=True, check=False)
        assert ss_res.returncode == 0
        assert "remediation" in (ss_res.stdout + ss_res.stderr).lower()
        assert not (plugin_data / "venv" / ".lock-hash").exists()

        mcp_res = subprocess.run(["sh", str(RUN_MCP_SH)], env=env, capture_output=True, text=True, check=False)
        assert mcp_res.returncode != 0
        assert mcp_res.stdout == ""
        assert "simulated network failure" in mcp_res.stderr
        assert "failed to provision" in mcp_res.stderr.lower()
        assert not (plugin_data / "venv" / ".lock-hash").exists()

    def test_paths_with_spaces_and_hooks_command_quoting(self, tmp_path: Path):
        space_base = tmp_path / "dir with spaces"
        plugin_root = space_base / "plugin root"
        plugin_data = space_base / "plugin data"
        (plugin_root / "hooks").mkdir(parents=True, exist_ok=True)
        plugin_data.mkdir(parents=True, exist_ok=True)
        (plugin_root / "uv.lock").write_text("version = 1\n", encoding="utf-8")
        shutil.copy2(SESSION_START_SH, plugin_root / "hooks" / "session-start.sh")
        shutil.copy2(RUN_MCP_SH, plugin_root / "hooks" / "run-mcp.sh")

        fake_uv = """#!/bin/sh
set -e
mkdir -p "${UV_PROJECT_ENVIRONMENT}/bin"
cat << 'EOF' > "${UV_PROJECT_ENVIRONMENT}/bin/meeting-notes-mcp"
#!/bin/sh
printf '{"spaces_ok": true}\\n'
EOF
chmod +x "${UV_PROJECT_ENVIRONMENT}/bin/meeting-notes-mcp"
"""
        bin_dir = _build_isolated_bin(tmp_path, fake_uv_body=fake_uv)
        env = {
            "PATH": str(bin_dir),
            "CLAUDE_PLUGIN_ROOT": str(plugin_root),
            "CLAUDE_PLUGIN_DATA": str(plugin_data),
        }

        hooks_cfg = json.loads(HOOKS_JSON_PATH.read_text(encoding="utf-8"))
        cmd = hooks_cfg["hooks"]["SessionStart"][0]["hooks"][0]["command"]
        ss_res = subprocess.run(["sh", "-c", cmd], env=env, capture_output=True, text=True, check=False)
        assert ss_res.returncode == 0, ss_res.stderr
        assert (plugin_data / "venv" / ".lock-hash").exists()

        mcp_res = subprocess.run(
            ["sh", str(plugin_root / "hooks" / "run-mcp.sh")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert mcp_res.returncode == 0, mcp_res.stderr
        assert json.loads(mcp_res.stdout.strip()) == {"spaces_ok": True}

