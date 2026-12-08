# Claude Code Plugin Specification

## Problem Statement

Users of `Meeting Notes Helper` who work inside Claude Code cannot install or use the project as a native Claude Code plugin. Today, connecting via MCP requires manually cloning the repository, editing a hardcoded local path in an unportable configuration file, maintaining a workspace-local `.env` file, and polluting whatever project directory Claude Code happens to open with generated artifact directories. In addition, core pipeline execution imports Gradio (requiring a heavy Web UI dependency for headless plugin installs), **Transcript** and **Screenshot** OCR evidence are not persisted alongside saved **Meeting Notes** for stateless follow-up Q&A, and the repository ships no Claude Code manifest, `userConfig` secret prompts, Skills, or automated Python runtime provisioning.

## Solution

Package `Meeting Notes Helper` directly at the repository root as a first-class, installable Claude Code plugin ready for both direct GitHub marketplace installation and submission to the official Claude Code Plugin Directory (`https://claude.ai/directory/manage`), while keeping standalone Gradio Web UI, Docker, and existing MCP client usage intact:

1. **Declarative Root Plugin & Marketplace Bundle**: Add root-level `.claude-plugin/plugin.json` (with 5 optional `userConfig` fields and OS keychain protection for sensitive keys), `.claude-plugin/marketplace.json`, `.mcp.json`, `hooks/hooks.json`, and 3 inline Skills (`generate-notes`, `meeting-chat`, `export-obsidian`).
2. **Lean, Gradio-Free Core & Isolated Plugin Data**: Decouple core orchestration and the MCP **Adapter** from Gradio (moving Gradio to an optional `ui` extra and removing unused dependencies), add standard Python packaging metadata and console script entrypoints, and isolate plugin artifacts and optional `.env` configuration under `MEETING_NOTES_DATA_DIR` (`${CLAUDE_PLUGIN_DATA}`) with deterministic configuration precedence.
3. **Zero-Friction Runtime Provisioning**: Add a POSIX `SessionStart` hook that provisions a lockfile-hash-cached `uv` virtual environment in `${CLAUDE_PLUGIN_DATA}/venv` (without Gradio) using non-blocking startup diagnostics, paired with a defensive MCP launcher wrapper that recovers or surfaces actionable guidance when prerequisites (`uv`, `ffmpeg`) are missing.
4. **Persisted Meeting Evidence & Claude-Native Follow-Up Q&A**: Persist `<stem>.evidence.json` alongside generated **Meeting Notes** and expose `get_meeting_evidence` and `recommend_capture_settings` MCP tools so Claude can recommend capture settings, generate **Meeting Notes**, answer grounded follow-up questions directly (inspecting **Screenshot** files when visual detail is needed), and export to Obsidian with optional default vault fallback.

## User Stories

1. As a Claude Code user, I want to install `Meeting Notes Helper` directly from its GitHub repository via `.claude-plugin/marketplace.json` or from the official Claude Code Plugin Directory, so that I do not have to clone the repository or hand-edit local MCP paths.
2. As a plugin maintainer, I want the plugin manifests to live at the repository root and pass `claude plugin validate --strict` and `claude --plugin-dir .`, so that a single repository serves standalone Web UI users, Docker deployments, and Claude Code plugin users without duplicating Python source code.
3. As a user installing the plugin, I want Claude Code to prompt me via `userConfig` for my core **Provider** URL, **Provider** key, chat model, Gemini transcription key, and default Obsidian vault path—storing keys in the OS keychain (`sensitive: true`)—so that my credentials stay out of plain workspace files.
4. As a user who already exports **Provider** keys in my shell environment, I want all `userConfig` fields to be optional and follow clear precedence (explicit tool argument → `userConfig` → shell environment → plugin data `.env`), so that existing environment setups continue working without re-entry.
5. As a standalone Web UI or Docker user, I want omitting `MEETING_NOTES_DATA_DIR` to preserve the existing current-working-directory artifact and `.env` resolution, so that local `main.py`, `mcp_server.py`, and Compose workflows do not break.
6. As a Claude Code plugin user, I want plugin runtime installation to omit Gradio and unused dependencies (`ddgs`, `ipykernel`), so that first-run environment provisioning is fast and lightweight.
7. As a plugin user starting Claude Code, I want a `SessionStart` hook to provision an isolated `uv` virtual environment in `${CLAUDE_PLUGIN_DATA}/venv` keyed on the `uv.lock` hash, so that subsequent sessions skip redundant installs and startup remains instant.
8. As a user whose machine lacks `uv` or starts offline on first run, I want the `SessionStart` hook to print clear remediation guidance and exit cleanly without blocking unrelated Claude Code sessions, while the MCP launcher reports the same actionable error if an MCP tool is invoked before provisioning succeeds.
9. As a developer using the plugin inside arbitrary code repositories, I want all staged **Recording** copies, **Transcript** files, **Screenshot** files, **Meeting Notes**, evidence JSON, and rendered HTML files to be stored inside `${CLAUDE_PLUGIN_DATA}/artifacts/`, so that my working repository stays completely clean.
10. As a user running `/meeting-notes-helper:generate-notes` with a **Recording**, I want Claude to check configuration status, call `recommend_capture_settings`, generate structured **Meeting Notes** in my chosen **Notes Style** and language, and return the key takeaways alongside saved artifact paths.
11. As a user running `/meeting-notes-helper:generate-notes` with a **Transcript**, I want **Recording** capture steps skipped automatically while still producing **Meeting Notes** and persisted evidence.
12. As a user running `/meeting-notes-helper:generate-notes` before configuring a **Provider** or transcription key, I want Claude to detect the missing setting via `meeting-notes://config/status` and guide me without exposing secret values.
13. As a user running `/meeting-notes-helper:meeting-chat`, I want Claude to load my **Meeting Notes** and persisted **Transcript** + **Screenshot** OCR evidence via `get_meeting_evidence` and answer follow-up questions directly in our conversation without paying for a second **Provider** call.
14. As a user asking about a chart, diagram, or slide in a **Recording**, I want Claude to inspect the persisted **Screenshot** file path referenced by `get_meeting_evidence` directly when OCR text alone is insufficient.
15. As a user running `/meeting-notes-helper:export-obsidian`, I want `prepare_obsidian_export` and `export_to_obsidian` to default to my configured `obsidian_vault_path` when I omit an explicit vault path, so that routine exports require minimal typing.
16. As a user exporting to Obsidian after asking follow-up questions in conversation, I want the `export-obsidian` Skill to summarize our in-session Q&A for FAQ distillation, preview the target folder, collision status, and FAQ draft, and require my confirmation before overwriting an existing meeting folder.
17. As an existing MCP client user (Claude Desktop, VS Code Copilot, Cursor), I want all 9 existing MCP tool names, 3 resource URIs, and root `main.py` / `mcp_server.py` entrypoints preserved, so that existing integrations continue working unchanged.
18. As a maintainer, I want all plugin manifest descriptions, `userConfig` labels, and Skills to strictly follow `GLOSSARY.md` terminology, so that user-facing language remains consistent across the Web UI and Claude Code.

## Implementation Decisions

### Deep Module 1 — Runtime & Config Module (`meeting_notes.bootstrap`)

* **Centralize Path & Configuration Locality**: Deepen `meeting_notes.bootstrap` as the single **Seam** owning runtime directories, `.env` discovery, and **Provider** / Obsidian configuration precedence, removing scattered `Path.cwd()` lookups from pipeline, video, and MCP **Modules**.
* **Artifact Root & `.env` Isolation**:
  * Add centralized path resolvers (`artifacts_root()`, `default_obsidian_vault_path()`).
  * When `MEETING_NOTES_DATA_DIR` is set, store all runtime artifacts under `<MEETING_NOTES_DATA_DIR>/artifacts/` (`uploads`, `transcripts`, `meeting_minutes`, `html`) and load optional `.env` overrides exclusively from `<MEETING_NOTES_DATA_DIR>/.env` (never from `Path.cwd() / ".env"`).
  * When `MEETING_NOTES_DATA_DIR` is unset (standalone mode), preserve `Path.cwd() / "artifacts"` and `Path.cwd() / ".env"` behavior.
* **Strict Configuration Precedence**:
  * Resolve **Provider** settings and Obsidian defaults in strict order: explicit tool argument → Claude Code plugin option (`CLAUDE_PLUGIN_OPTION_*` injected by `userConfig`) → shell environment (`LLM_*`, `OPENAI_*`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `LLM_OBSIDIAN_VAULT_PATH`) → data-dir or standalone `.env`.
  * Map the 5 `userConfig` option variables (`CLAUDE_PLUGIN_OPTION_LLM_BASE_URL`, `CLAUDE_PLUGIN_OPTION_LLM_API_KEY`, `CLAUDE_PLUGIN_OPTION_LLM_MODEL`, `CLAUDE_PLUGIN_OPTION_GEMINI_API_KEY`, `CLAUDE_PLUGIN_OPTION_OBSIDIAN_VAULT_PATH`) into `ProxyDefaults`, transcription key resolution, and `default_obsidian_vault_path()`.
  * Continue masking all secret keys in configuration status output so raw credentials never enter tool responses.

### Deep Module 2 — Pipeline Module (`PipelineService`) & Gradio Decoupling

* **Remove Gradio Coupling from Core Logic**:
  * Eliminate all `gradio` imports from `PipelineService` and the MCP **Adapter**.
  * Replace `gr.Error` raises in `PipelineService` with structured domain exceptions (e.g., `MeetingNotesError`, preserving existing `ConfigurationError` and `NoAudioStreamError`).
  * Accept an optional plain callable progress callback `(fraction: float, desc: str = "") -> None` (defaulting to a no-op) instead of `gr.Progress`.
  * Translate domain exceptions into `gr.Error` at the `MeetingNotesApp` Web UI **Adapter** **Seam** so existing Gradio error banners and retry behavior remain identical.
* **Persisted Evidence Sidecar (`<stem>.evidence.json`)**:
  * At the end of `PipelineService.run_pipeline`, persist `<stem>.evidence.json` alongside `<stem>.minutes.md` for both **Recording** and **Transcript**-only runs.
  * Contract fields of `<stem>.evidence.json`:
    * `schema_version`: integer (`1`)
    * `source_type`: `"recording"` or `"transcript"`
    * `source_filename`: original input filename
    * `minutes_file`: saved `.minutes.md` filename
    * `transcript_path`: path to persisted **Transcript** file (nullable when user-supplied **Transcript** is stored inline)
    * `transcript_text`: full **Transcript** text when user-supplied or when no separate plain **Transcript** file exists (omitted or nullable when referenced via `transcript_path` to avoid duplication, resolved transparently by `get_meeting_evidence`)
    * `screenshots_dir`: directory containing extracted **Screenshot** files (nullable for **Transcript**-only runs)
    * `screenshots`: ordered list of `{index, timestamp, image_path, ocr_text, keywords}`
    * `notes_style`: chosen **Notes Style**
    * `output_language`: generated **Meeting Notes** language
    * `generated_at`: ISO-8601 timestamp
* **HTML Output Isolation & Obsidian Default Vault Fallback**:
  * Write rendered HTML **Meeting Notes** into `<artifacts_root>/html/` when `MEETING_NOTES_DATA_DIR` is set (preserving `tempfile.gettempdir()` in standalone mode when unset).
  * Allow `prepare_obsidian_export` and `export_to_obsidian` to accept an omitted or blank `vault_path` when `default_obsidian_vault_path()` resolves to a configured directory, failing with a clear validation error if neither is provided.

### Deep Module 3 — Packaging & MCP Adapter (`meeting_notes.mcp_server`)

* **Standard Python Packaging & Lean Dependencies**:
  * Add `[build-system]` (`setuptools`) and `[project.scripts]` (`meeting-notes-mcp`, `meeting-notes-ui`) to `pyproject.toml`.
  * House the `FastMCP` server implementation inside the installable `meeting_notes` package (`meeting_notes.mcp_server`), keeping root `mcp_server.py` and `main.py` as thin backward-compatible shims so existing invocations (`uv run python main.py`, `uv run python mcp_server.py`, Docker, and test imports) continue working unchanged.
  * Move `gradio` into `[project.optional-dependencies]` under `ui`, and remove unused `ddgs` and `ipykernel` from core dependencies (leaving `pytesseract` optional and lazily imported).
  * Update the Docker build and CI workflow to install `--extra ui` where Web UI execution or UI tests run, and add a CI check verifying that the pipeline and MCP tests pass in a lean environment without `--extra ui` (`gradio` absent).
* **MCP Interface Extensions (Backward-Compatible)**:
  * Keep all 9 existing tool names and 3 resource URIs (`meeting-notes://minutes/latest`, `meeting-notes://minutes/list`, `meeting-notes://config/status`) unchanged.
  * Enrich `generate_meeting_notes` JSON output with `evidence_path` and `screenshots_dir`.
  * Add `get_meeting_evidence(minutes_file: str | None = None)`: resolves the specified `.minutes.md` file (or latest when omitted), loads `<stem>.evidence.json` (hydrating `transcript_text` from `transcript_path` when external), and returns structured JSON with **Transcript** text and **Screenshot** OCR metadata and file paths, or an actionable error if missing.
  * Add `recommend_capture_settings(recording_path: str)`: wraps `PipelineService.recommend_capture_settings` and returns recommended **Screenshot** interval, max **Screenshots**, duration, and payload-budget guidance as JSON.
  * Update `prepare_obsidian_export` and `export_to_obsidian` so `vault_path: str | None = None` falls back to `default_obsidian_vault_path()`.

### Deep Module 4 — Claude Code Plugin Bundle, Hooks & Skills

* **Declarative Manifests**:
  * Root `.claude-plugin/plugin.json`: declares `name` (`"meeting-notes-helper"`), `displayName` (`"Meeting Notes Helper"`), semantic `version`, `description`, `author`, `repository`, `license` (`"MIT"`), and 5 optional `userConfig` entries (`llm_base_url`, `llm_api_key` with `sensitive: true`, `llm_model`, `gemini_api_key` with `sensitive: true`, `obsidian_vault_path`) using `GLOSSARY.md` wording.
  * Root `.claude-plugin/marketplace.json`: self-hosted marketplace descriptor pointing to the repository root plugin for direct GitHub installation.
* **MCP Registration (`.mcp.json`)**:
  * Declares a `stdio` server named `meeting-notes-helper` running `${CLAUDE_PLUGIN_ROOT}/hooks/run-mcp.sh` with `MEETING_NOTES_DATA_DIR: "${CLAUDE_PLUGIN_DATA}"`, containing zero hardcoded developer filesystem paths.
* **Runtime Provisioning (`hooks/hooks.json`, `hooks/session-start.sh`, `hooks/run-mcp.sh`)**:
  * `hooks/hooks.json` registers a `SessionStart` hook (`"matcher": "startup"`) executing `${CLAUDE_PLUGIN_ROOT}/hooks/session-start.sh`.
  * `hooks/session-start.sh` (POSIX `sh` for macOS, Linux, and Windows WSL/Git Bash): checks for `uv` (emitting clear installation guidance and exiting `0` if missing), compares the SHA-256 hash of `${CLAUDE_PLUGIN_ROOT}/uv.lock` against `${CLAUDE_PLUGIN_DATA}/venv/.lock-hash`, and runs `UV_PROJECT_ENVIRONMENT="${CLAUDE_PLUGIN_DATA}/venv" uv sync --frozen --no-dev --project "${CLAUDE_PLUGIN_ROOT}"` only when missing or stale. On network/sync error, emits actionable remediation and exits `0` so unrelated sessions are never blocked.
  * `hooks/run-mcp.sh` (POSIX `sh`): checks `${CLAUDE_PLUGIN_DATA}/venv/bin/meeting-notes-mcp`; if absent or stale, invokes the lockfile-checked sync once; if `uv` is missing or sync fails, writes clear remediation instructions to `stderr` and exits non-zero cleanly instead of failing with raw missing-binary errors; otherwise `exec`s `${CLAUDE_PLUGIN_DATA}/venv/bin/meeting-notes-mcp`.
* **Inline Skills (`skills/`)**:
  * `skills/generate-notes/SKILL.md` (`/meeting-notes-helper:generate-notes`): inspects `meeting-notes://config/status`, guides missing **Provider** or transcription key configuration without exposing secrets, runs `recommend_capture_settings` for a **Recording**, executes `generate_meeting_notes`, and reports takeaways and saved artifact paths.
  * `skills/meeting-chat/SKILL.md` (`/meeting-notes-helper:meeting-chat`): calls `get_latest_meeting_minutes` (or `get_meeting_minutes`) and `get_meeting_evidence`, answers grounded follow-up questions inline using Claude's conversation context, and directs Claude to `Read` specific **Screenshot** image paths when visual detail is needed.
  * `skills/export-obsidian/SKILL.md` (`/meeting-notes-helper:export-obsidian`): calls `prepare_obsidian_export` first (forwarding a concise summary of any in-session follow-up Q&A for FAQ distillation), presents the target folder, collision warning, and FAQ preview, requires explicit user confirmation before overwriting, then calls `export_to_obsidian`.
  * All 3 Skills run inline (no `context: fork`), introduce no custom subagents in v1, and strictly conform to `GLOSSARY.md`.

## Testing Decisions

* **What Makes a Good Test**: Tests exercise external behavior at each **Module**'s **Seam** using existing fakes (`FakeLLMService`, `FakeVideoService`), isolated `tmp_path` directories, and real shell/CLI verification — never asserting on private helper internals or leaving embedded shell scripts unvalidated.
* **Seams to Test**:
  * **Runtime & Config Seam (`meeting_notes.bootstrap`)**: Configuration precedence (`explicit → CLAUDE_PLUGIN_OPTION_* → shell env → data-dir/standalone .env`), `MEETING_NOTES_DATA_DIR` artifact isolation vs. standalone `Path.cwd()` defaults, secret masking, and `default_obsidian_vault_path()`.
  * **Pipeline Seam (`PipelineService`)**: `<stem>.evidence.json` persistence for both **Recording** and **Transcript**-only runs, isolated HTML and artifact paths under `MEETING_NOTES_DATA_DIR`, domain exception raising without `gradio` installed, Gradio UI **Adapter** exception-to-`gr.Error` translation, and a CI check running core + MCP tests in a lean no-`ui` environment.
  * **MCP Adapter Seam (`meeting_notes.mcp_server` + root shim)**: `get_meeting_evidence` (explicit file, default latest, missing evidence error), `recommend_capture_settings`, enriched `generate_meeting_notes` payload (`evidence_path`, `screenshots_dir`), optional `vault_path` fallback in `prepare_obsidian_export` / `export_to_obsidian`, and root `mcp_server` import compatibility.
  * **Plugin Bundle & Bootstrap Seam (`.claude-plugin/`, `.mcp.json`, `hooks/`, `skills/`)**: Manifest JSON schema and cross-reference checks; real `sh -n` syntax validation plus isolated subprocess tests for `hooks/session-start.sh` and `hooks/run-mcp.sh` (missing `uv`, lockfile-hash cache hit/skip, non-zero `uv sync` failure returning exit `0` warning on `SessionStart` vs. actionable `stderr` on `run-mcp.sh`); `claude plugin validate --strict` when the `claude` CLI is available; and extended terminology tests verifying `GLOSSARY.md` conformance across plugin manifests, `userConfig` labels, and all 3 Skills.
* **Prior Art**: `tests/conftest.py` (`FakeLLMService`, `FakeVideoService`), `tests/test_e2e_pipeline.py`, `tests/test_mcp_server.py`, `tests/test_ui_handlers.py`, and `tests/test_terminology.py`.

## Out of Scope

* Antigravity (`plugin.json`, `mcp_config.json`, `sidecar://`, `ui://` MCP Apps) and DeepSeek Harness (`dsh` npm/Cordis wrapper) plugin **Adapters** (tracked separately once shared core refactors land).
* Exposing a **Provider**-backed `query_meeting` MCP tool or persisting ADR 0001 multi-version **Notes Version** chat histories on disk (see [ADR 0002](../docs/adr/0002-claude-native-meeting-qa-over-persisted-evidence.md)).
* Native Windows PowerShell hook or launcher scripts in v1 (macOS, Linux, and Windows WSL/Git Bash are supported via POSIX `sh`).
* Custom Claude Code subagents (`agents/`), LSP servers, or embedded Gradio Web UI hosting inside Claude Code.
* Streamable HTTP (`--transport streamable-http`) remote MCP server mode or live microphone/system-audio capture.

## Further Notes

* **Domain Glossary & ADRs**: [GLOSSARY.md](../GLOSSARY.md), [ADR 0001](../docs/adr/0001-isolated-versioned-meeting-chat.md), [ADR 0002](../docs/adr/0002-claude-native-meeting-qa-over-persisted-evidence.md), and [Obsidian Vault Export Specification](./obsidian-vault-export.md).
* **Official Directory Submission**: Submitting to the official Claude Code Plugin Directory requires a public GitHub repository, `README.md`, passing `claude plugin validate --strict`, and submitting via `https://claude.ai/directory/manage` (pull requests to `anthropics/claude-plugins-official` are deprecated).
