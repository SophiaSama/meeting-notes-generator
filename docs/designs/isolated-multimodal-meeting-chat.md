# Isolated, Token-Budgeted, Multimodal Meeting Chat

*   **Author:** ruiping
*   **Status:** Implemented (Reconciled with ADR-0001 and Gradio 6.15.2)
*   **Date:** 2026-11-25 (Updated 2026-11-30)

--------------------------------------------------------------------------------

## Overview

This design isolates **Meeting Chat** (QnA) from **Meeting Notes** generation in `meeting-notes-generator` across three areas:

1.  **Dedicated per-turn QnA token budget:** QnA enforces its own context-window token cap independent of notes generation's `LLM_MAX_CHAT_REQUEST_BYTES` and `LLM_DIRECT_TRANSCRIPT_CHAR_LIMIT`. The budget accounts for input tokens (system prompt, transcript, frame OCR, chat history, current question), user-attached image tokens, output tokens, and reasoning tokens when reasoning is enabled. Under budget pressure, QnA trims or drops generated `markdown_notes` before `transcript_evidence` or frame metadata, and surfaces budget status both in the Meeting Chat header and inline in the assistant reply.
2.  **Multimodal image attachments in Meeting Chat:** Users can attach screenshots or annotated drawings to their questions in Meeting Chat, with image tokens counted against the per-turn budget.
3.  **Same-meeting note-version selector with parallel chat sessions:** Regenerating notes for the same **Recording** or **Transcript** appends a version entry (up to a configurable `.env` cap defaulting to `3`, evicting the oldest version when exceeded) and starts a fresh chat session. Each version keeps its own isolated `chat_history` keyed by `generation_id` in parallel, while the **Meeting Notes** tab continues to display the latest generated notes.

## The Problem

Today, **Meeting Chat** and **Meeting Notes** generation are coupled in ways that cause silent quality degradation and budget conflicts:

*   **Shared byte limits instead of per-turn token accounting:** `PipelineService._assemble_budgeted_qa_messages` relies on notes generation's `LLM_MAX_CHAT_REQUEST_BYTES` and `LLM_DIRECT_TRANSCRIPT_CHAR_LIMIT`. Byte-size checks do not model context-window token limits, vision image token consumption, or output and reasoning token reservations.
*   **Derived notes outlast primary evidence under trimming:** When a QnA request exceeds the byte limit, `_assemble_budgeted_qa_messages` truncates `transcript_evidence` down to 200 characters before truncating `markdown_notes`. Any omission or hallucination in the generated notes can steer QnA answers after the raw transcript has been cut.
*   **No support for user-attached images:** `chat_input` is a text-only `gr.Textbox`, `_normalize_chat_history` flattens messages to strings, and `query_meeting` rejects empty text queries, blocking image-only or screenshot-annotated questions.
*   **No multi-version chat isolation:** `MeetingNotesApp` holds only a single `meeting_context` in `gr.State` and overwrites prior generations on regeneration, with no `generation_id` binding `chat_history` to a specific notes generation.

## Goals

*   Decouple QnA's per-turn context-window token budget from notes generation's `LLM_MAX_CHAT_REQUEST_BYTES` and `LLM_DIRECT_TRANSCRIPT_CHAR_LIMIT`.
*   Account for input tokens, frame OCR tokens, user-attached vision image tokens, output tokens, and reasoning tokens in QnA budgeting.
*   Enforce value-ordered trimming when the QnA budget is tight: trim oldest `chat_history` (and older turn images) and `markdown_notes` before `frames_metadata` or `transcript_evidence`.
*   Display budget-limit status in both a Meeting Chat header status line and inline in the assistant reply whenever trimming occurs or condensed digest evidence is used.
*   Support user-attached images in Meeting Chat (`gr.MultimodalTextbox`) while preserving starter-chip clicks and plain-string `query_meeting` callers.
*   Provide a same-meeting generated-notes version selector in Meeting Chat labeled with `v{N} · {Notes Style} · {Output Language} · {model} · {timestamp}`, capped by a `.env` variable (default `3`, evicting oldest when exceeded).
*   Isolate each version's `chat_history` in parallel by `generation_id`, starting a fresh chat on regeneration and restoring the selected version's isolated chat on switch, while keeping the latest generated notes in the **Meeting Notes** tab.

## Non-Goals

*   Cumulative multi-turn session token budgets or billing quotas across a meeting.
*   Sending all captured meeting screenshots as raw vision images on every QnA turn (meeting screenshots remain indexed by timestamp and OCR text/keywords).
*   Cross-meeting version history or persisting note versions across app restarts or `Reset`.
*   Switching the **Meeting Notes** tab display when the user switches versions in the **Meeting Chat** selector.

## Open Questions

*   *Resolved:* **Vision-unsupported model fallback:** If a user attaches a new **Chat Attachment** while a text-only model rejects `image_url` content, `query_meeting` raises an actionable `gr.Error` asking the user to select a vision-capable model in **Provider Settings** or remove the Chat Attachment (rendered inline by `query_meeting_safe`). If the user switches to a text-only model mid-session without new attachments, `query_meeting` automatically strips prior-turn images to `[User attached image]` and retries once.

## Critical User Journeys (CUJs)

### CUJ 1: Tight Token Budget Prioritizes Primary Evidence and Notifies User

*   **Given**: A meeting with generated **Meeting Notes**, a long transcript (or condensed digest), frame OCR metadata, and an active QnA context-window cap.
*   **When**: The user asks a follow-up question in **Meeting Chat** whose combined input, OCR, attached image, output, and reasoning tokens exceed the usable QnA context window.
*   **Then**: The budget assembler trims oldest `chat_history` turns and trims or drops `markdown_notes` before touching `frames_metadata` or `transcript_evidence`, completes the LLM call within budget, and displays the budget-limit status in both the Meeting Chat header and inline in the assistant reply.

### CUJ 2: Multimodal Question with Annotated Screenshot

*   **Given**: Valid `MeetingContext` for an active meeting and a vision-capable model selected.
*   **When**: The user attaches a screenshot with drawings in Meeting Chat (with or without accompanying text) and submits.
*   **Then**: The attached image's estimated vision tokens are counted against the per-turn QnA budget, the image is sent as a multimodal `image_url` content block, and the assistant answers using both the attached image and the meeting context.

### CUJ 3: Regenerating Notes and Switching Parallel Chat Sessions

*   **Given**: A meeting with `v1` **Meeting Notes** and an active `v1` chat conversation in **Meeting Chat**.
*   **When**: The user regenerates notes for the same **Recording** or **Transcript** (for example, in a different **Notes Style** or **Output Language**), asks questions in the fresh `v2` chat session, and then selects `v1` in the Meeting Chat version selector.
*   **Then**: Regenerating creates `v2`, clears the visible chat to a fresh empty session, and keeps `v2` in the **Meeting Notes** tab. Selecting `v1` in Meeting Chat restores `v1`'s isolated `chat_history` and grounds subsequent turns in `v1`'s `MeetingContext` without modifying the **Meeting Notes** tab. When versions exceed the `.env` cap (default `3`), the oldest version and its chat history are evicted.

--------------------------------------------------------------------------------

## Technical Plan (Architecture)

### 1. Decoupled Per-Turn QnA Token Budget

QnA budgeting is separated from notes generation's `LLM_MAX_CHAT_REQUEST_BYTES` and `LLM_DIRECT_TRANSCRIPT_CHAR_LIMIT` via a dedicated QnA budget policy in `meeting_notes/pipeline.py`:

*   **New Configuration (`.env` / `PipelineService`):**
    *   `LLM_QA_CONTEXT_WINDOW_TOKENS` (default `128000`)
    *   `LLM_QA_SAFETY_RATIO` (default `0.90`)
    *   `LLM_QA_IMAGE_TOKENS_DEFAULT` (default `1024`, fallback when image dimensions cannot be read)
    *   `LLM_QA_MAX_NOTE_VERSIONS` (default `3`, minimum `1`)
    *   `LLM_QA_MAX_IMAGES_PER_TURN` (default `4`, minimum `1`)
*   **Token Accounting (`_estimate_qa_tokens`):**
    *   `usable_window = int(context_window_tokens * safety_ratio)`
    *   `reserved_completion = min(_qa_max_tokens(model), max(1, usable_window // 2))` (clamped `<= 50%` of `usable_window`; `_qa_max_tokens` scales to `DEFAULT_REASONING_QA_MAX_TOKENS` when `_is_reasoning_model(model)` is true or when explicit `reasoning_effort` is enabled and not `"none"`).
    *   `available_input_tokens = max(1, usable_window - reserved_completion)`
    *   Text tokens (system prompt, `transcript_evidence`, `frames_metadata` OCR, `markdown_notes`, `chat_history`, current question) are estimated conservatively from UTF-8 byte length (`ceil(len(utf8_bytes) / 3)` plus per-message overhead) without adding a `tiktoken` dependency.
    *   Attached vision image tokens are estimated from `PIL.Image` dimensions using a tile formula (`85 + 170 * ceil(width / 512) * ceil(height / 512)`), falling back to `LLM_QA_IMAGE_TOKENS_DEFAULT`.
*   **Value-Ordered Eviction Pyramid (`_assemble_budgeted_qa_messages`):**
    When `estimated_input_tokens > available_input_tokens`, trim in strict order:
    1.  Replace image blocks in *older* `chat_history` turns with a text placeholder (`[User attached image]`), then drop oldest `chat_history` turns in user/assistant pairs.
    2.  Trim or drop `markdown_notes` (down to `0` characters, omitting the empty section) before touching primary evidence.
    3.  Trim verbose `frames_metadata` OCR text and keywords while keeping screenshot indices and timestamps.
    4.  Trim `transcript_evidence` only as a last resort.
*   **Dual Budget & Digest Status Reporting:**
    *   `LLMService._log_call_diagnostics` logs provider-reported `input_tokens`, `output_tokens`, and `reasoning_tokens` internally, while `_assemble_budgeted_qa_messages` returns both the budgeted `messages` and a structured `QABudgetReport` (`budget_limit_reached`, `trimmed_sections`, `is_condensed_digest`, `estimated_input_tokens`, `reserved_completion_tokens`, `usable_window_tokens`, `context_window_tokens`).
    *   `query_meeting` appends a concise inline notice to the assistant reply when `budget_limit_reached` or `is_condensed_digest` is true, and returns `QAReplyResult((reply, updated_history), budget_report=...)` so the UI updates the Meeting Chat header status line (`qa_budget_status`) per `generation_id`.

```text
+-------------------------------------------------------------------+
|                  Per-Turn QnA Token Budget                        |
|  usable_window = context_window * safety_ratio                    |
|  available_input = usable_window - reserved(output + reasoning)   |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|  Value-Ordered Eviction Pyramid (when input > available_input)    |
|  1. Old chat_history images -> "[User attached image]" -> turns   |
|  2. Generated markdown_notes (trimmed -> dropped to 0)            |
|  3. Frame OCR text (keep timestamps & screenshot indices)         |
|  4. transcript_evidence (last resort)                             |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|  Dual Status Surface                                              |
|  - Meeting Chat header status bar                                 |
|  - Inline notice in assistant reply (budget reached / digest)     |
+-------------------------------------------------------------------+
```

### 2. Multimodal Image Attachments in Meeting Chat

*   **UI Input (`meeting_notes/ui.py`):** Replace `gr.Textbox` (`chat_input`) with `gr.MultimodalTextbox(file_count="multiple", submit_btn=False, file_types=["image"])` (Gradio `6.15.2`), allowing users to attach or paste screenshots with drawings alongside text. Update `_on_starter_click` to populate `{"text": question, "files": []}` and clear submitted inputs with `{"text": "", "files": []}`.
*   **Gradio History vs. Provider Payload (`gr.Chatbot` & `PipelineService`):**
    *   `gr.Chatbot` history stores Gradio file-path items (`{"path": ...}`), never OpenAI `image_url` blocks directly.
    *   `PipelineService` caps attachments at `LLM_QA_MAX_IMAGES_PER_TURN` (default `4`), normalizes images via `PIL.Image` (EXIF transpose, `RGBA`/`LA`/`P` -> `RGB`, max `1568px` longest side, JPEG quality `82`), and encodes base64 `image_url` payloads on demand only when assembling provider request messages.
*   **Pipeline API (`meeting_notes/pipeline.py`):**
    *   Accept either `str` or `dict` (`{"text": ..., "files": [...]}`) in `_on_chat_submit`, and add optional `attachments: list[str] | None = None` to `query_meeting` and `query_meeting_safe` so existing string-only callers and tests remain compatible.
    *   Allow image-only queries when `attachments` is non-empty and `question` text is blank.
    *   Update `_normalize_chat_history` to preserve Gradio `{"path": ...}` file-path items (and `image_url` blocks when passed programmatically) alongside text instead of flattening multimodal entries to `str`, while keeping text-only messages as plain `str`.
    *   If a text-only model/provider rejects `image_url` content on new attachments, catch the provider error and render an actionable inline message instructing the user to select a vision-capable model or remove the attached image; when switching mid-session to a text-only model without new attachments, retry with prior-turn images stripped.

### 3. Same-Meeting Version Store & Parallel Chat Sessions

*   **Versioned `MeetingContext` (`meeting_notes/pipeline.py`):**
    *   Add `generation_id` (UUID string), `version_number` (monotonic `int`: `v1`, `v2`, `v3`, `v4`, ... never renumbered after eviction), `created_at` (`HH:MM:SS`), `model` (`str`), `version_label` (`v{N} · {Notes Style} · {Output Language} · {model} · {timestamp}`), `source_signature` (content SHA-256 hex digest of the effective source, with Recording bytes taking precedence over Transcript when `video_file` is provided), and `is_condensed_digest` (`bool`).
*   **Session State (`meeting_notes/ui.py`):**
    *   Replace single `meeting_context_state` with:
        *   `meeting_versions_state`: ordered list of `MeetingContext` entries for the current meeting, capped at `LLM_QA_MAX_NOTE_VERSIONS` (default `3`, evicting the oldest version and its chat history + budget status when exceeded while keeping `version_number` monotonic).
        *   `active_generation_id_state`: `str | None` tracking which version is active in Meeting Chat.
        *   `chat_histories_state`: `dict[str, list]` mapping `generation_id -> chat_history` in parallel.
        *   `qa_budget_statuses_state`: `dict[str, str]` mapping `generation_id -> formatted qa_budget_status` in parallel.
    *   **On Generate / Regenerate:** Compare `source_signature` with the existing versions. If it matches the same meeting, append the new version with monotonic `version_number` (evicting oldest if over cap), set `active_generation_id` to the new `generation_id`, initialize `chat_histories[new_id] = []` and `qa_budget_statuses[new_id]`, clear `chatbot` to `[]`, show `starter_row`, and update the **Meeting Notes** tab with the latest generated notes. If `source_signature` differs (new Recording/Transcript), clear prior versions and start at `v1`.
    *   **On Failed Generation:** If a failed run matches the existing `source_signature` (same-source regeneration), preserve existing versions, chat histories, and prior **Meeting Notes** outputs while displaying the error banner; if the failed run is for a new source, clear prior versions and chat state.
    *   **On Version Selector Change (in Meeting Chat):** Wire `notes_version_selector.input(...)` (not `.change()`) to switch `active_generation_id`, load `chat_histories[selected_id]` into `chatbot`, hide `starter_row` when the active session has messages (show when empty), restore `qa_budget_statuses[selected_id]` into `qa_budget_status`, and apply the selected **Notes Version**'s `output_language` in **Meeting Chat**. Leave the **Meeting Notes** tab pinned to the latest generated notes.
    *   **On Clear Chat:** Clear only `chat_histories[active_generation_id] = []`, reset `qa_budget_statuses[active_generation_id]`, reset `chatbot`, and show `starter_row`.
    *   **On Reset:** Clear `meeting_versions_state`, `active_generation_id_state`, `chat_histories_state`, `qa_budget_statuses_state`, `chatbot`, `starter_row`, and `qa_budget_status`.

```text
[Generate Notes]
       |
       +--> Same source_signature?
       |       |-- Yes --> Append v(N) (evict oldest if > LLM_QA_MAX_NOTE_VERSIONS)
       |       |-- No  --> Clear prior versions, start at v1
       |
       +--> Set active_generation_id = new_id
       +--> chat_histories[new_id] = []   (fresh chat session)
       +--> Meeting Notes tab = latest notes

[User switches Version Dropdown in Meeting Chat to v(K)]
       |
       +--> active_generation_id = v(K).generation_id
       +--> chatbot = chat_histories[v(K).generation_id]
       +--> Meeting Notes tab unchanged (stays on latest notes)
```

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Performance & Latency:** Token estimation runs in-memory in sub-millisecond time without external tokenizer downloads. Evicting older turn image payloads prevents Gradio `gr.State` and request payloads from growing unboundedly across multi-turn multimodal sessions.
*   **Backward Compatibility:** `PipelineService.query_meeting` and `query_meeting_safe` keep existing positional arguments and default `attachments=None`, so existing unit tests and programmatic callers continue to work without modification.
*   **Non-Functional / Configurability:** All new limits (`LLM_QA_CONTEXT_WINDOW_TOKENS`, `LLM_QA_SAFETY_RATIO`, `LLM_QA_IMAGE_TOKENS_DEFAULT`, `LLM_QA_MAX_NOTE_VERSIONS`, `LLM_QA_MAX_IMAGES_PER_TURN`) are exposed via `.env` with safe defaults.
*   **Note on Chat Language:** In **Meeting Chat**, the selected **Notes Version**'s `output_language` takes precedence over the UI language dropdown so switching between versions preserves each version's language context.

--------------------------------------------------------------------------------

## Alternatives Considered

### Alternative A: Keep Byte-Based Budget (`LLM_MAX_CHAT_REQUEST_BYTES`) and Only Reorder Trimming

*   **Pros**: Small diff in `_assemble_budgeted_qa_messages`; reuses existing JSON byte-estimation helpers.
*   **Cons**: Payload byte count does not reflect model context-window limits, reasoning token reservations, or vision image token costs, and leaves QnA coupled to notes generation limits.
*   **Reason for Rejection**: Rejected by author: QnA requires its own per-turn context-window token budget accounting for input, OCR, vision image, output, and reasoning tokens.

### Alternative B: Add `tiktoken` for Provider-Specific Token Counting

*   **Pros**: Exact BPE token counts for OpenAI GPT text models.
*   **Cons**: Introduces a new dependency in `pyproject.toml`, and still only approximates non-OpenAI models, reasoning budgets, and varying vision image tokenizers behind arbitrary OpenAI-compatible `base_url` endpoints.
*   **Reason for Rejection**: Rejected by author: a conservative deterministic UTF-8 and `PIL.Image` tile-based estimator avoids dependency bloat and works across arbitrary OpenAI-compatible providers, with actual usage logged from `LLMResponse`.

### Alternative C: Hard-Clear `chat_history` on Every Version Switch

*   **Pros**: Simpler `MeetingNotesApp` state without a per-`generation_id` history dictionary.
*   **Cons**: Switching from `v2` back to `v1` destroys the user's previous `v1` Q&A conversation.
*   **Reason for Rejection**: Rejected by author: regenerating notes starts a fresh empty chat session for the new version, while each generated version stores its own isolated `chat_history` in parallel so switching versions restores that version's conversation.

### Alternative D: Sync the Meeting Notes Tab When Switching Versions in Meeting Chat

*   **Pros**: Ensures the **Meeting Notes** tab and **Meeting Chat** tab always show the same version.
*   **Cons**: Replaces the latest generated notes on screen when the user only wants to inspect or query an earlier version in chat.
*   **Reason for Rejection**: Rejected by author: the latest generated notes must remain displayed in the **Meeting Notes** tab while Meeting Chat switches between versions.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

### Target Files to Create/Modify

#### 1. `./meeting_notes/pipeline.py` (Modify)

*   **Type / Scope**: Core Pipeline & QnA Service
*   **Proposed Changes**:
    *   **Why**: Decouple QnA from notes generation's byte/character limits, enforce value-ordered token budgeting, support multimodal QnA image attachments, and stamp `MeetingContext` with version and source identity metadata.
    *   **What**:
        *   Add QnA-specific config accessors on `PipelineService`: `_qa_context_window_tokens()` (`LLM_QA_CONTEXT_WINDOW_TOKENS`, default `128000`), `_qa_safety_ratio()` (`LLM_QA_SAFETY_RATIO`, default `0.90`), `_qa_image_tokens_default()` (`LLM_QA_IMAGE_TOKENS_DEFAULT`, default `1024`), and `max_note_versions()` (`LLM_QA_MAX_NOTE_VERSIONS`, default `3`, min `1`).
        *   Extend `build_meeting_context` and `MeetingContext` schema to include `generation_id` (UUID), `version_number` (`int`), `created_at` (`str`), `model` (`str`), `output_language` (`str`), `version_label` (`v{N} · {Notes Style} · {Output Language} · {model} · {timestamp}`), and `source_signature` (deterministic identifier for the source recording or transcript).
        *   Add deterministic token estimation helpers (`_estimate_text_tokens`, `_estimate_image_tokens` via `PIL.Image` tile formula, `_estimate_message_tokens`) and `QABudgetReport` dataclass/dict capturing `budget_limit_reached`, `trimmed_sections`, `is_condensed_digest`, `estimated_input_tokens`, `reserved_completion_tokens`, and `usable_window_tokens`.
        *   Update `_assemble_budgeted_qa_messages` to compute `available_input = int(context_window * safety_ratio) - reserved_completion` (where `reserved_completion` accounts for output + reasoning tokens via `_qa_max_tokens` and `reasoning_effort`), and evict in strict order: (1) old `chat_history` image payloads then oldest `chat_history` pairs, (2) `markdown_notes` down to `0`, (3) `frames_metadata` OCR text while keeping frame index/timestamp, (4) `transcript_evidence`.
        *   Update `_normalize_chat_history` to preserve multimodal message parts (`text` and `image_url`) instead of flattening everything to `str`.
        *   Update `query_meeting` and `query_meeting_safe` to accept optional `attachments: list[str] | None = None`, allow image-only queries when `attachments` is non-empty, encode attached images to `image_url` data URLs, catch vision-unsupported model errors with an actionable `gr.Error`, append inline budget/digest status notices to the reply when triggered, and expose the `QABudgetReport` (via an optional `return_budget_report: bool = False` parameter or companion method) while keeping existing callers backward-compatible.

#### 2. `./meeting_notes/ui.py` (Modify)

*   **Type / Scope**: Gradio UI & Session State Management
*   **Proposed Changes**:
    *   **Why**: Support multimodal image attachments in Meeting Chat, manage up to `N` same-meeting note versions with parallel isolated chat sessions, display budget-limit status in the Meeting Chat header, and keep the **Meeting Notes** tab on the latest generation.
    *   **What**:
        *   Replace `meeting_context_state` with `meeting_versions_state` (`list[dict]` or ordered `dict[str, dict]`, capped at `PipelineService.max_note_versions()` with oldest-version eviction), `active_generation_id_state` (`str | None`), and `chat_histories_state` (`dict[str, list]`).
        *   In the **Meeting Chat** tab (`id="meeting-chat"`), add a `notes_version_selector` (`gr.Dropdown`) labeled with `v{N} · {Notes Style} · {Output Language} · {model} · {timestamp}` and a `qa_budget_status` (`gr.Markdown`) status line above `chatbot`.
        *   Replace `chat_input` (`gr.Textbox`) with `gr.MultimodalTextbox(file_types=["image"], ...)` and update `_on_starter_click` to return `{"text": question, "files": []}`.
        *   Update `_on_generate_click` (and pipeline completion handler) to compare `source_signature`: append new version (evicting oldest if over cap) when matching the same meeting, or reset versions to `v1` when a new source is used; set `active_generation_id` to the new version, initialize `chat_histories[new_id] = []`, clear `chatbot` to `[]`, and keep the **Meeting Notes** tab updated with the latest generated notes.
        *   Add `_on_version_select` handler for `notes_version_selector`: switch `active_generation_id`, load `chat_histories[selected_id]` into `chatbot`, update `starter_row` visibility, and refresh `qa_budget_status` without changing the **Meeting Notes** tab.
        *   Update `_on_chat_submit` to parse both `dict` (`{"text": ..., "files": [...]}`) and `str` inputs, query `query_meeting_safe` against the active version's `MeetingContext`, store the updated history under `chat_histories[active_generation_id]`, and update `qa_budget_status`.
        *   Update `_on_clear_chat` to clear only `chat_histories[active_generation_id]` and `chatbot`; update `_on_reset` to clear all version and chat states.

#### 3. `./.env.example` (Modify)

*   **Type / Scope**: Environment Configuration Documentation
*   **Proposed Changes**:
    *   **Why**: Document the new QnA-specific token budget and version-cap environment variables so operators can configure them independently of notes generation.
    *   **What**: Add commented examples and defaults for `LLM_QA_CONTEXT_WINDOW_TOKENS=128000`, `LLM_QA_SAFETY_RATIO=0.90`, `LLM_QA_IMAGE_TOKENS_DEFAULT=1024`, and `LLM_QA_MAX_NOTE_VERSIONS=3`.

#### 4. `./specs/meeting-qa-chatbot.md` (Modify)

*   **Type / Scope**: Feature Specification
*   **Proposed Changes**:
    *   **Why**: Align the existing QnA specification with the new requirements for user-attached images, decoupled token budgeting, and same-meeting multi-version chat isolation.
    *   **What**: Update the scope section to distinguish user-attached QnA images (supported) from raw meeting screenshots (still OCR + timestamp indexed), document the value-ordered eviction pyramid, and specify same-meeting versioned chat isolation.

#### 5. `./tests/test_meeting_qa_chatbot.py`, `./tests/test_meeting_qa_lifecycle.py`, `./tests/test_meeting_qa_resilience.py` (Modify)

*   **Type / Scope**: Unit & Resilience Tests
*   **Proposed Changes**:
    *   **Why**: Verify decoupled token budgeting, value-ordered trimming, multimodal attachment handling, and `generation_id` isolation in `PipelineService`.
    *   **What**:
        *   Verify changing `LLM_MAX_CHAT_REQUEST_BYTES` or `LLM_DIRECT_TRANSCRIPT_CHAR_LIMIT` does not alter QnA's token budget.
        *   Verify tight `LLM_QA_CONTEXT_WINDOW_TOKENS` trims `chat_history` and `markdown_notes` (down to `0`) before `frames_metadata` or `transcript_evidence`, and sets `budget_limit_reached=True` with an inline reply notice.
        *   Verify reasoning-enabled calls reserve `DEFAULT_REASONING_QA_MAX_TOKENS` from the context window.
        *   Verify multimodal image attachments (including image-only queries, tile-based image token estimation, and older-turn image eviction) and actionable errors on vision-unsupported models.

#### 6. `./meeting_notes/views.py` (Modify)

*   **Type / Scope**: Pure View State Helpers
*   **Proposed Changes**:
    *   **Why**: Preserve prior **Notes Versions**, **Meeting Notes**, and **Meeting Chat** state when a same-source regeneration fails while still surfacing an actionable error banner.
    *   **What**: Add `fail_regeneration_preserving_results(...)` returning a `ResultsPaneState` with `results_visible=True`, `error_visible=True`, and preserved prior artifacts.

#### 7. `./GLOSSARY.md` & `./docs/adr/0001-isolated-versioned-meeting-chat.md` (Modify / Create)

*   **Type / Scope**: Domain Glossary & Architectural Decision Record
*   **Proposed Changes**:
    *   **Why**: Define **Notes Version** and **Chat Attachment** canonically and record irreversible architecture trade-offs.
    *   **What**: Update `GLOSSARY.md` and create `docs/adr/0001-isolated-versioned-meeting-chat.md`.

#### 8. `./tests/test_ui_handlers.py`, `./tests/test_views.py`, `./tests/test_terminology.py`, `./tests/test_m4_empirical_challenge.py`, `./tests/test_theme_e2e.py` (Modify)

*   **Type / Scope**: UI Handler, View, Terminology & E2E Tests
*   **Proposed Changes**:
    *   **Why**: Verify versioned session management, parallel `chat_history` isolation, version cap eviction, multimodal UI input handling, canonical terminology, and Light/Dark theme contrast in `MeetingNotesApp`.
    *   **What**:
        *   Verify regenerating notes on the same `source_signature` appends `v2`, clears `chatbot` to `[]`, and preserves `v1`'s `chat_history` in `chat_histories_state`.
        *   Verify switching `notes_version_selector` restores `v1`'s `chat_history` and leaves **Meeting Notes** tab outputs untouched.
        *   Verify `LLM_QA_MAX_NOTE_VERSIONS` (default `3`) evicts the oldest version on the 4th regeneration, `Clear Chat` clears only the active version, and new `source_signature` or `Reset` clears all versions.
        *   Verify `qa_budget_status` updates when budget trimming occurs, `_on_starter_click` returns `{"text": ..., "files": []}`, `test_terminology.py` enforces canonical labels on `notes_version_selector` and `chat_input`, and `test_theme_e2e.py` checks Light/Dark visibility and contrast for `.notes-version-selector` and `.qa-budget-status`.

### Verification Plan

*   **Unit & UI Handler Tests**:
    *   `.venv/bin/pytest tests/test_meeting_qa_chatbot.py tests/test_meeting_qa_lifecycle.py tests/test_meeting_qa_resilience.py tests/test_ui_handlers.py tests/test_views.py tests/test_terminology.py -q`
*   **Full Test Suite Regression Check**:
    *   `.venv/bin/pytest -q` (`366 passed, 0 failed`)
*   **Static Analysis / Syntax Check**:
    *   `.venv/bin/python -m py_compile meeting_notes/pipeline.py meeting_notes/ui.py meeting_notes/views.py` (exit `0`)
*   **Manual E2E Check**:
    *   Generate notes for a recording, ask a question with an attached screenshot, regenerate notes in a different style/language, verify fresh chat starts, switch back to `v1` in Meeting Chat while **Meeting Notes** stays on `v2`, and verify budget status notice under a low `LLM_QA_CONTEXT_WINDOW_TOKENS` setting.

--------------------------------------------------------------------------------

*Drafted with EGM*
