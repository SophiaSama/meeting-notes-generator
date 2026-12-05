## Problem Statement

Even after incremental CSS and layout fixes, `Meeting Notes Helper` still feels like a crowded, utilitarian Gradio form rather than a calm, modern workspace. Two large upload boxes sit side by side even though only one input source is used per run; a full-width `Provider Settings` bar and stacked controls create heavy border clutter; full-width text stretching and leaked export `<style>` / `.theme-picker` markup degrade `Meeting Notes` readability; and applying art-style skins directly to dense form controls makes the main workspace look jarring.

## Solution

Replace the Gradio frontend with a focused, zero-build web workspace served by FastAPI using a single **Warm Editorial Studio** design system (warm paper light mode, warm charcoal dark mode, serif document headings, crisp sans-serif controls, and a single terracotta accent). Keep the main chrome minimal: a single-row 56px top bar with a clickable `Provider` status pill, light/dark toggle, and subtle `Reset` action; `Provider Settings` tucked into an on-demand modal dialog; a 340px studio rail with a single mutually-exclusive `Recording` / `Transcript` upload zone and collapsible `Capture settings`; and a wide editorial reading canvas with 4-stage live progress, `Rendered Meeting Notes` (constrained to ~72ch reading width), `Markdown`, `Screenshots` with lightbox zoom, and `Meeting Chat`. Move all 7 art-style `Export Theme` options exclusively into an `Export Preview` modal with a sandboxed `<iframe>` preview and `Auto / Light / Dark` mode selector.

## User Stories

1. As a user opening `Meeting Notes Helper`, I want a clean single-row top bar with the product title, `Provider` status pill, Light/Dark toggle, and subtle `Reset` button, so that the workspace feels calm and uncluttered immediately.
2. As a user with no API key configured in `.env`, I want the page to load without a blocking popup, highlight the `Provider` pill as `Not configured — Set up`, show a light inline hint near `Generate Meeting Notes`, and open `Provider Settings` automatically if I click `Generate Meeting Notes` before configuring, so that onboarding is non-intrusive yet clear.
3. As a security-conscious user, I want the server never to send raw `.env` API keys to the browser or persist manually entered keys in `localStorage`, so that credentials remain protected.
4. As a user testing my `Provider`, I want to edit Base URL, API Key (blank keeps server default), Model, and Reasoning effort inside the `Provider Settings` dialog and click `Test Connection` to update the top-bar `Provider` pill, so that I trust the active configuration.
5. As a user uploading input, I want a single unified dropzone with a `Recording` / `Transcript` switcher where uploading one automatically replaces the other, so that the UI matches pipeline behavior and eliminates unused upload boxes.
6. As a user uploading a `Recording`, I want `Capture settings` (`Screenshot interval` and `Max screenshots`) tucked inside a collapsible disclosure showing the active summary (e.g. `Every 30s · max 8`) and recommended request-budget hint, and hidden automatically when a `Transcript` is active, so that the sidebar stays clean.
7. As a user re-uploading a previously seen `Recording`, I want an inline duplicate notice in the sidebar without interrupting my workflow, so that I know the staged file will be reused.
8. As a user waiting for generation, I want `Generate Meeting Notes` locked as `Generating...` and the right canvas showing a 4-stage progress card (`Extracting Screenshots` → `Transcribing` → `Summarizing` → `Done`, marking the first two `Skipped` for `Transcript`-only runs) with live elapsed time, so that long runs feel predictable.
9. As a user reading generated `Meeting Notes`, I want `Rendered Meeting Notes` displayed in a clean editorial reading column (~72ch max width) with export `<style>` and `.theme-picker` stripped out, so that typography, blockquotes, lists, and `Screenshot` figures render cleanly without style leakage.
10. As a user inspecting `Screenshots`, I want the `Screenshots` tab shown only when `Screenshots` exist, with a responsive grid and click-to-zoom lightbox dialog, so that I can inspect slides clearly.
11. As a user asking follow-up questions in `Meeting Chat`, I want Markdown-formatted replies, clickable starter question chips (`What were the action items?`, `Who owns what?`) that prefill the input without auto-sending, Enter-to-send (`Shift+Enter` for newline), and `Clear Chat`, so that Q&A feels natural.
12. As a user preparing to share `Meeting Notes`, I want an `Export Preview` button that opens a wide modal displaying visual swatch cards for all 7 `Export Theme` options (`Default`, `Ink Wash`, `Ukiyo-e`, `Rococo`, `Impressionism`, `Hand-drawn Meadow`, `Yellow Cartoon`), an `Auto / Light / Dark` mode selector, and a sandboxed live `<iframe>` preview (with `.theme-picker` hidden in preview to avoid duplicate controls), so that I can pick the best presentation style without affecting the main workspace.
13. As a user downloading `Meeting Notes`, I want the downloaded `.html` file to preserve the standalone embedded theme/mode picker while pre-selecting my chosen `Export Theme` and mode, and I want the quick `Download HTML` button in the toolbar to reuse my last selected `Export Theme` from `localStorage`, so that sharing takes one click.
14. As a user toggling Light/Dark mode in the main workspace, I want the UI to follow OS `prefers-color-scheme` by default, remember explicit overrides, and sync across tabs without changing the main workspace into an art theme, so that contrast and readability stay consistent.
15. As a user on a narrow viewport (`<= 960px`) or navigating by keyboard, I want the workspace to stack cleanly with a sticky `Generate Meeting Notes` action and full keyboard/dialog accessibility (`Esc`, light-dismiss, focus rings, ARIA tabs), so that the app works smoothly everywhere.

## Implementation Decisions

- **Architecture & Runtime**: Replace Gradio's UI (`ui.py` removed) with a FastAPI + Uvicorn server (`web.py`) serving zero-build static assets (`index.html`, `styles.css`, `app.js`). `main.py` launches the web server on `MEETING_NOTES_HOST` (default `127.0.0.1`) across ports `7860–7870`, keeping `Dockerfile`, `docker-compose.yml`, `pyproject.toml`, `pipeline.py`, `llm.py`, `video.py`, and `mcp_server.py` intact.
- **Session & Streaming API**:
  - Per-tab isolated session store keyed by `session_id` with bounded temp directories and explicit cleanup on `Reset` (zero global mutable meeting state).
  - Endpoints: `GET /`, `GET /api/config` (returns masked key status, styles, languages, reasoning choices, starter questions, and `theme_catalog()`), `POST /api/test-connection`, `POST /api/sessions/{sid}/upload` (single-source mutual exclusion, duplicate lookup, capture recommendation), `DELETE /api/sessions/{sid}/upload/{kind}`, `POST /api/sessions/{sid}/generate` (returns `202` `job_id`), `GET /api/sessions/{sid}/jobs/{job_id}/events` (SSE stream emitting `progress`, `complete`, `error` with classified cause/fix), `GET /api/sessions/{sid}/screenshots/{index}`, `GET /api/sessions/{sid}/export` (`theme`, `mode`, `download` query params), `POST /api/sessions/{sid}/chat`, `DELETE /api/sessions/{sid}/chat`, `POST /api/sessions/{sid}/reset`.
- **HTML Preview & Retheming Helpers**:
  - `extract_notes_preview_html(html_doc)` extracts the `<body>` fragment and strips `<style>`, `<script>`, and `.theme-picker` blocks for clean main-UI rendering.
  - `retheme_exported_html(html_doc, theme, mode, *, hide_picker=False)` updates `data-art-theme`, `data-mode`, and `<select>` `selected` options, hiding `.theme-picker` only in preview mode.
  - `theme_catalog()` exposes palette metadata for all 7 themes so the frontend renders accurate swatch cards.
- **Frontend Standards**:
  - Main workspace uses CSS `light-dark()` tokens driven by `<meta name="color-scheme" content="light dark">` and an inline FOUC-prevention script.
  - Modals (`Provider Settings`, `Export Preview`, `Screenshot Lightbox`) use native `<dialog closedby="any">` with `.showModal()`, Safari light-dismiss fallback, and `@starting-style` / `allow-discrete` top-layer transitions with reduced-motion support.
  - `Export Preview` renders inside `<iframe sandbox="allow-scripts">` to guarantee complete CSS isolation from the host app.

## Testing Decisions

- **Seam 1 — Pure HTML & Theme Functions**: Unit-test `extract_notes_preview_html`, `retheme_exported_html`, and `theme_catalog()` alongside existing contrast/dark-palette checks in `test_themes.py`.
- **Seam 2 — FastAPI HTTP & SSE Interface**: Use FastAPI `TestClient` with fake LLM/Video/Pipeline services to test masked config, connection testing, single-source upload replacement & duplicate detection, SSE 4-stage progress & classified error events, screenshot serving, export preview (`hide_picker=True`) vs download (`hide_picker=False`), Meeting Chat, Reset, and multi-session isolation.
- **Seam 3 — Playwright Live Browser E2E**: Launch the real FastAPI/Uvicorn server and verify Light/Dark toggling & cross-tab sync, absence of `data-art-theme` on the main UI, non-blocking Provider dialog, Recording upload & generation flow, tab switching, `Export Preview` modal switching all `Export Theme` styles inside the `<iframe>` without mutating the host UI, and visual screenshot inspection.
- **Legacy Test Migration**: Remove Gradio-only tests (`test_ui_handlers.py`, `test_theme_e2e.py`) and migrate `MeetingNotesApp`-coupled tests in `test_terminology.py`, `test_meeting_qa_chatbot.py`, `test_meeting_qa_lifecycle.py`, and `test_m4_empirical_challenge.py` to the FastAPI seam while preserving all `PipelineService` tests unchanged.

## Out of Scope

- Multi-session run history or database persistence.
- Mid-run generation cancellation (`Cancel` button).
- Token-by-token streaming in `Meeting Chat`.
- User-defined custom `Export Theme` creation.
- Removing `gradio` from `pipeline.py`, `mcp_server.py`, or `pyproject.toml`.

## Further Notes

- Vocabulary follows `GLOSSARY.md`.
- Architectural decisions recorded in `docs/adr/0002-fastapi-zero-build-web-ui.md` and `docs/adr/0003-export-only-art-themes.md`.
- Supersedes main-UI art-theming in `specs/art-style-themes.md` and builds on the functional UX lessons from `specs/polished-ui.md` and `specs/ui-fast-wins.md`.
