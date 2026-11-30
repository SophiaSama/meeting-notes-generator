# Meeting Chat Specification

## Problem Statement

After generating structured **Meeting Notes** from a **Recording** or **Transcript**, users often have follow-up questions that the static summary does not directly answer—such as specific details mentioned in passing during the discussion, exact wording or numbers from a captured **Screenshot**, clarification on who raised a concern, or ad-hoc reformulations of action items. In addition, users frequently regenerate **Meeting Notes** in another **Notes Style** or **Output Language**, attach visual **Chat Attachments** (such as annotated screenshots) to clarify questions, and ask detailed follow-up questions on long meetings where naive byte-based truncation would cut primary **Transcript** evidence before derived **Meeting Notes**.

## Solution

Provide an interactive, isolated, multimodal **Meeting Chat** directly inside **Meeting Notes Helper** once **Meeting Notes** generation completes:

1. **Decoupled per-turn token budget with value-ordered eviction:** **Meeting Chat** enforces its own context-window token budget independent of notes generation's byte and character limits, reserving output and reasoning tokens (clamped `<= 50%` of the usable window) and evicting lower-value derived/historical context (**Chat Attachments** in older turns -> oldest turns -> generated **Meeting Notes** -> **Screenshot** OCR hints -> **Transcript** evidence) while surfacing budget and digest status in both the **Meeting Chat** header (`qa_budget_status`) and inline replies.
2. **Multimodal Chat Attachments:** Users can attach up to `LLM_QA_MAX_IMAGES_PER_TURN` (`4`) **Chat Attachments** per turn via `gr.MultimodalTextbox`, with image tokens counted against the per-turn budget.
3. **Same-meeting Notes Versions with parallel chat sessions:** Regenerating **Meeting Notes** for the same **Recording** or **Transcript** (matching content SHA-256 `source_signature`) appends a new **Notes Version** with a monotonic `version_number` (`v1`, `v2`, `v3`, `v4`, ...) up to `LLM_QA_MAX_NOTE_VERSIONS` (default `3`), starts a fresh isolated **Meeting Chat** session keyed by `generation_id`, and keeps the **Meeting Notes** tab pinned to the latest successful generation while **Meeting Chat** switches versions.

## User Stories

1. As a meeting participant, I want **Meeting Chat** to become available after **Meeting Notes** are generated, so that I can immediately ask follow-up questions about the meeting without leaving the app.
2. As a meeting participant, I want **Meeting Chat** to indicate clearly when no **Meeting Notes** have been generated yet, so that I know I must generate notes before querying meeting content.
3. As a meeting participant, I want my questions to be answered using both the generated **Meeting Notes** and the underlying **Transcript** (or condensed **Transcript** digest for long **Recordings**), with primary **Transcript** and **Screenshot** evidence prioritized over derived **Meeting Notes** when the token budget is tight.
4. As a meeting participant who supplied a **Recording**, I want **Meeting Chat** to have access to captured **Screenshot** timestamps and extracted OCR text hints, so that I can ask about visual content shown during the meeting.
5. As a meeting participant, I want to include up to `4` **Chat Attachments** (e.g., an annotated screenshot) with or without text in a **Meeting Chat** turn, so that I can ask visual follow-up questions.
6. As a meeting participant, I want to ask multi-turn follow-up questions where **Meeting Chat** remembers earlier turns in the active **Notes Version**'s conversation, so that I can drill down on a topic naturally.
7. As a meeting participant, I want **Meeting Chat** to cite or reference relevant timestamps, speakers, or **Screenshot** numbers when that evidence is present in the **Transcript** or OCR metadata, so that I can verify answers against meeting artifacts.
8. As a meeting participant, I want **Meeting Chat** to explicitly state when a question cannot be answered from the meeting content rather than fabricating facts.
9. As a user configuring **Provider** settings, I want **Meeting Chat** to reuse the active **Provider Settings** (Base URL, API Key, Model, and Reasoning Effort) from the application header, and apply changes to Model or Reasoning Effort on subsequent turns.
10. As a user working with reasoning-capable models (such as Kimi, o1/o3/o4, or DeepSeek reasoners), I want **Meeting Chat** to display only the final visible answer without internal chain-of-thought and recover transparently from output-limit errors.
11. As a meeting participant regenerating **Meeting Notes** for the same **Recording** or **Transcript**, I want a **Notes Version** selector in **Meeting Chat** so I can switch between recent **Notes Versions** and restore each version's isolated conversation while the **Meeting Notes** tab stays on the latest generation.
12. As a meeting participant, I want a failed same-source regeneration to preserve my existing **Notes Versions** and **Meeting Chat** sessions while displaying an error banner, whereas a failed run on a new source clears prior state.
13. As a meeting participant, I want a "Clear Chat" action that resets only the active **Notes Version**'s conversation and budget status, and a global "Reset" button (or generating **Meeting Notes** for a new **Recording** or **Transcript**) that clears all **Notes Versions** and chat sessions.
14. As a multilingual user, I want **Meeting Chat** to use the selected **Notes Version**'s `output_language` by default (or respond in the language of my question when appropriate).
15. As a user, I want friendly, inline error feedback if a **Provider** connection error, unsupported-vision rejection, or invalid input occurs during a turn without losing my generated **Meeting Notes**.

## Implementation Decisions

### Deep Module & Seam Placement
- **Extend `PipelineService` as the single primary deep module**: `PipelineService` owns meeting Q&A context construction, token-budget accounting, value-ordered eviction, image normalization/encoding, and question answering.
- **Versioned Session Context Payload (`MeetingContext`)**:
  - When `PipelineService.run_pipeline` (and `run_pipeline_safe`) completes a run, it constructs a JSON-serializable `MeetingContext` containing:
    - `info`: **Recording**/**Transcript** metadata (`filename`, `duration`, `duration_str`, `size_mb`, `resolution`).
    - `markdown_notes`: the generated **Meeting Notes** markdown body.
    - `transcript_evidence`: the full **Transcript** text (or condensed **Transcript** digest when the raw **Transcript** exceeded the map-reduce trigger threshold).
    - `transcript_source_label`: whether the evidence is the full **Transcript** or a condensed digest.
    - `frames_metadata`: lightweight, serializable **Screenshot** summaries (`index`, `time_str`, `ocr_text`, `ocr_keywords`) without raw PIL images or base64 blobs.
    - `output_language` and `notes_style`: settings selected during generation.
    - `model`: the **Provider** model used for generation.
    - `generation_id`: UUID string identifying this **Notes Version**.
    - `version_number`: monotonic `int` (`1`, `2`, `3`, `4`, ... never renumbered after eviction).
    - `created_at`: local `HH:MM:SS` timestamp string.
    - `version_label`: `v{N} · {Notes Style} · {Output Language} · {model} · {created_at}`.
    - `source_signature`: content SHA-256 hex digest of the effective source (matching `_run_pipeline_impl` precedence where `video_file` bytes take precedence over `transcript_file` contents).
    - `is_condensed_digest`: `bool` indicating whether `transcript_evidence` is a condensed digest.

### Module Interfaces
- **`PipelineService`**:
  - Configuration accessors: `LLM_QA_CONTEXT_WINDOW_TOKENS` (default `128000`, min `512`), `LLM_QA_SAFETY_RATIO` (default `0.90`, clamped `0.1..1.0`), `LLM_QA_IMAGE_TOKENS_DEFAULT` (default `1024`, min `64`), `max_note_versions()` via `LLM_QA_MAX_NOTE_VERSIONS` (default `3`, min `1`), and `LLM_QA_MAX_IMAGES_PER_TURN` (default `4`, min `1`).
  - `compute_source_signature(video_file=None, transcript_file=None, transcript_text=None)`: returns deterministic SHA-256 hex digest of the effective source (`""` if none readable).
  - `QABudgetReport` (frozen dataclass) and `QAReplyResult(tuple)` carrying `(reply, updated_history)` plus `.budget_report`.
  - `format_qa_budget_status(report, version_label="")`: formats canonical status text for the **Meeting Chat** header (`qa_budget_status`).
  - `query_meeting(question, chat_history, meeting_context, base_url, api_key, model, output_language=None, reasoning_effort=None, attachments=None)` and `query_meeting_safe(...)`:
    - Validates `meeting_context`, `base_url`, `model`, and ensures either `question` or `attachments` is non-empty.
    - Normalizes up to `4` **Chat Attachments** per turn (max `1568px` longest side, JPEG quality `82`), storing Gradio file-path items (`{"path": ...}`) in `updated_history` while encoding base64 `image_url` payloads on demand for **Provider** calls.
    - Enters `self.llm_service.reasoning_effort(reasoning_effort)` and reserves completion/reasoning tokens clamped `<= 50%` of `usable_window`.
    - Assembles messages using deterministic UTF-8 + `PIL.Image` tile token estimation and value-ordered eviction, omitting empty **Meeting Notes** sections when trimmed to `0` and appending inline notices only when `budget_limit_reached` or `is_condensed_digest` is true.
    - Calls `_call_llm_with_length_retry` with stage `"meeting_qa"` and handles vision-unsupported **Provider** errors (actionable error on new attachments; automatic retry stripping prior-turn images when switching mid-session to a text-only model without new attachments).
- **`MeetingNotesApp` (`meeting_notes/ui.py` & `meeting_notes/views.py` / Gradio `6.15.2` contract)**:
  - Browser-session-isolated `gr.State` components: `meeting_versions_state`, `active_generation_id_state`, `chat_histories_state`, and `qa_budget_statuses_state` (tracking `qa_budget_status` per `generation_id`), with `meeting_context_state` kept synced to the active **Notes Version** for compatibility.
  - Inside the **Meeting Chat** tab:
    - `notes_version_selector` (`gr.Dropdown`, `label="Meeting Notes version"`, wired with `.input(...)`, hidden until at least one **Notes Version** exists).
    - `qa_budget_status` (`gr.Markdown` header status line styled with `var(--body-text-color)` for Light/Dark theme contrast).
    - `starter_row` (hidden when the active **Notes Version**'s chat session has messages, visible when empty).
    - `chatbot` (`gr.Chatbot`, `label="Meeting Chat"`), storing Gradio file-path items (`{"path": ...}`), never OpenAI `image_url` blocks directly.
    - `chat_input` (`gr.MultimodalTextbox(file_count="multiple", submit_btn=False, file_types=["image"], placeholder="Ask a question about the meeting...")`), plus "Send" and "Clear Chat" buttons.
  - On **Meeting Notes** generation:
    - Same `source_signature` appends a new **Notes Version** with monotonic `version_number` (`v2`, `v3`, `v4`, ...), evicts the oldest version beyond `max_note_versions()`, starts a fresh empty chat session, pins the **Meeting Notes** tab to the latest generation, and selects the new version in **Meeting Chat**.
    - Different `source_signature` clears prior versions and starts at `v1`.
    - Failed same-source regeneration preserves existing versions via `views.fail_regeneration_preserving_results(...)` and displays an error banner; failed new-source runs clear prior versions via `views.fail_generation(...)`.
  - On `notes_version_selector.input`: switches `active_generation_id`, restores that version's `chat_history` and `qa_budget_status`, updates `starter_row` visibility, uses the selected **Notes Version**'s `output_language` in **Meeting Chat**, and leaves the **Meeting Notes** tab untouched.

### Architectural & Prompt Budgeting Decisions
- **Text-Grounded Screenshots + On-Demand Chat Attachment Encoding**:
  - Captured **Screenshots** from a **Recording** remain indexed by timestamp and OCR text/keywords rather than re-sending all captured **Screenshots** as raw images on every turn.
  - User-supplied **Chat Attachments** are stored as Gradio file-path items (`{"path": ...}`) in chat history and converted to base64 `image_url` payloads only on demand when calling the **Provider**, preventing session-state bloat.
- **Session Isolation**:
  - Neither `PipelineService` nor `MeetingNotesApp` stores active meeting state on `self`; all versioned contexts, histories, and budget statuses flow through `gr.State` and explicit parameters.

## Testing Decisions

### Seams & Modules to Test
- **Primary Seams**: `PipelineService` (`run_pipeline`, `query_meeting`, `query_meeting_safe`, `compute_source_signature`, `max_note_versions`, `format_qa_budget_status`, `build_meeting_context`), `views` (`fail_regeneration_preserving_results`, `fail_generation`), and `MeetingNotesApp` UI handlers in `tests/test_meeting_qa_chatbot.py`, `tests/test_meeting_qa_lifecycle.py`, `tests/test_meeting_qa_resilience.py`, `tests/test_ui_handlers.py`, `tests/test_views.py`, `tests/test_terminology.py`, `tests/test_m4_empirical_challenge.py`, and `tests/test_theme_e2e.py` (including Light/Dark visibility and contrast checks for `.notes-version-selector` and `.qa-budget-status`).
- **Scenarios to Cover**:
  1. **End-to-end Generate-then-Query Flow**: Video and **Transcript**-only runs populate versioned `MeetingContext` (`generation_id`, `version_number`, `source_signature`, `model`, `version_label`) and ground `query_meeting` answers.
  2. **Decoupled Token Budget & Value-Ordered Eviction**: Tight `LLM_QA_CONTEXT_WINDOW_TOKENS` trims older turns and **Meeting Notes** before **Screenshot** OCR and **Transcript**, clamps `reserved_completion <= 50%` of usable window, and emits `QABudgetReport` + inline notices.
  3. **Multimodal Chat Attachments**: Up to `4` **Chat Attachments** per turn (including image-only turns), normalized to max `1568px` JPEG quality `82`, Gradio file-path history items, older-turn image eviction, and vision-unsupported **Provider** handling.
  4. **Same-Meeting Notes Version Isolation**: Monotonic `version_number`, cap eviction, `.input()` version switching without altering the **Meeting Notes** tab, selected **Notes Version** `output_language` precedence, `starter_row` visibility, per-`generation_id` `qa_budget_status`, and failed same-source regeneration preservation.
  5. **Guardrails & Recovery**: Missing context, blank query without attachments, `reasoning_effort` propagation, and output-limit retry/fallback recovery.

## Out of Scope

- Cross-meeting search or querying across multiple historical `.minutes.md` files simultaneously.
- Persistent database storage of chat logs or **Notes Versions** across browser reloads or server restarts.
- Vector database / embedding index (RAG) infrastructure.
- Re-sending raw base64 **Recording** **Screenshots** on every **Meeting Chat** turn.
- Voice/audio input for **Meeting Chat**.

## Further Notes

- Follow the repository's existing Kimi / reasoning model handling conventions documented in [docs/kimi-reasoning-response-handling.md](../docs/kimi-reasoning-response-handling.md) so that `reasoning_content` is never leaked into visible **Meeting Chat** bubbles.
- Related architecture and domain docs: [GLOSSARY.md](../GLOSSARY.md), [Isolated, Token-Budgeted, Multimodal Meeting Chat Design](../docs/designs/isolated-multimodal-meeting-chat.md), and [ADR-0001](../docs/adr/0001-isolated-versioned-meeting-chat.md).
