# ADR 0001: Isolated, Token-Budgeted, Multimodal Meeting Chat

* **Date:** 2026-11-29
* **Status:** Accepted

## Context

**Meeting Chat** was previously coupled to **Meeting Notes** generation's byte and character limits (`LLM_MAX_CHAT_REQUEST_BYTES`, `LLM_DIRECT_TRANSCRIPT_CHAR_LIMIT`), truncated **Transcript** evidence before derived **Meeting Notes** under budget pressure, lacked support for user-supplied **Chat Attachments**, and overwrote prior **Meeting Notes** and chat history on regeneration.

## Decisions

### (a) Value-Ordered Token Budget Eviction

**Meeting Chat** enforces its own per-turn context-window token budget (`LLM_QA_CONTEXT_WINDOW_TOKENS`, `LLM_QA_SAFETY_RATIO`, `LLM_QA_IMAGE_TOKENS_DEFAULT`) decoupled from notes generation's byte and character limits. Output and reasoning token reservations are clamped to `<= 50%` of the usable context window so input evidence is never starved. When estimated input tokens exceed the remaining usable window, context is trimmed in strict value order from lowest-value derived/historical state to highest-value primary evidence:

1. Older **Chat Attachments** in prior turns (replaced with `[User attached image]`), then oldest chat turns in pairs
2. Generated **Meeting Notes** (`markdown_notes`, trimmed down to `0` characters and omitted when empty)
3. **Screenshot** OCR text and keywords (preserving **Screenshot** indices and timestamps)
4. **Transcript** evidence (last resort)

### (b) Pinning the Meeting Notes Tab While Switching Chat Versions

Regenerating **Meeting Notes** for the same **Recording** or **Transcript** (identified by content SHA-256 `source_signature`) appends a new **Notes Version** with a monotonic `version_number` (`v1`, `v2`, `v3`, `v4`, ...) up to `LLM_QA_MAX_NOTE_VERSIONS` (default `3`, evicting the oldest version when exceeded). Each **Notes Version** owns an isolated chat history and budget status keyed by `generation_id`.

* The **Meeting Notes** tab stays pinned to the latest successful generation.
* **Meeting Chat** provides a **Notes Version** selector (`notes_version_selector` wired via `.input()`) that switches `active_generation_id`, restores that version's isolated chat history and budget status, updates starter-question visibility, and applies that version's `output_language` without changing the **Meeting Notes** tab.

### (c) Gradio File-Path Items in Chat History with On-Demand Base64 Encoding

In Gradio `6.15.2`, `gr.Chatbot` stores **Chat Attachments** in conversation history as lightweight Gradio file-path items (`{"path": ...}`), never OpenAI `image_url` blocks directly. Images (capped at `LLM_QA_MAX_IMAGES_PER_TURN=4`, normalized via `PIL.Image` to max `1568px` longest side at JPEG quality `82`) are encoded into base64 `image_url` data URLs only on demand inside `PipelineService` when assembling a **Provider** request.

## Consequences

* **Positive:** Primary **Transcript** and **Screenshot** timestamp evidence outlives derived **Meeting Notes** under tight budgets; users can compare **Notes Versions** and ask follow-up questions in parallel isolated sessions without losing latest notes; Gradio session state remains small and JSON-serializable without persisted base64 blobs.
* **Tradeoff:** Token estimation uses a deterministic UTF-8 byte + `PIL.Image` tile approximation instead of model-specific tokenizers, and attached image paths in history rely on temporary/staged files remaining readable on disk for the lifetime of the session.
