# ADR 0002: Claude-Native Follow-Up Q&A Over Persisted Evidence

* **Date:** 2026-12-07
* **Status:** Accepted

## Context

In **Meeting Notes Helper**, [ADR 0001](./0001-isolated-versioned-meeting-chat.md) stores an ephemeral `MeetingContext` in Gradio session state and routes **Meeting Chat** turns through the configured **Provider** with value-ordered token budgeting and isolated **Notes Version** chat sessions. When packaging **Meeting Notes Helper** as a Claude Code plugin, MCP tool calls are stateless across turns, and Claude Code itself is already an interactive multimodal conversational agent with access to the user's conversation context and local files.

## Decision

For v1 of the Claude Code plugin, do **not** expose a **Provider**-backed `query_meeting` MCP tool or persist multi-version **Notes Version** chat histories on disk. Instead, persist a lightweight sidecar evidence file (`<stem>.evidence.json`) alongside each saved **Meeting Notes** artifact—capturing the **Transcript** text or path and **Screenshot** OCR text, timestamps, keywords, and image paths—and expose a read-only `get_meeting_evidence` MCP tool so Claude answers follow-up questions natively in the user's conversation (and can inspect **Screenshot** files directly when visual detail matters). When exporting to Obsidian, the `export-obsidian` Skill passes a concise summary of any in-session follow-up Q&A to `prepare_obsidian_export` and `export_to_obsidian` for FAQ distillation.

## Considered Options

* **Option A (Chosen):** Claude-native Q&A over persisted evidence (`<stem>.evidence.json` + `get_meeting_evidence`).
* **Option B (Rejected for v1):** Persisting full `MeetingContext` and **Notes Version** state on disk and exposing `PipelineService.query_meeting` as an MCP tool.

## Consequences

* **Positive:** Eliminates double-LLM billing for follow-up questions; leverages Claude Code's native context window and direct **Screenshot** inspection; keeps MCP tools stateless and simple.
* **Tradeoff:** Claude Code plugin users do not get ADR 0001's **Provider**-level model or reasoning switching or isolated parallel **Notes Version** chat sessions inside MCP (those remain in the Gradio Web UI); future multi-platform parity can still layer a stateful Q&A tool on top of `<stem>.evidence.json` without breaking the v1 evidence schema.
