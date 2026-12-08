---
name: generate-notes
description: Generate structured Meeting Notes from a Recording or Transcript using Meeting Notes Helper.
argument-hint: "[recording-or-transcript-path] [notes-style]"
allowed-tools:
  - ReadMcpResourceTool
  - ListMcpResourcesTool
  - mcp__plugin_meeting-notes-helper_meeting-notes-helper__test_llm_connection
  - mcp__plugin_meeting-notes-helper_meeting-notes-helper__recommend_capture_settings
  - mcp__plugin_meeting-notes-helper_meeting-notes-helper__generate_meeting_notes
  - mcp__plugin_meeting-notes-helper_meeting-notes-helper__list_note_styles
---

# Generate Meeting Notes

Run **Meeting Notes Helper** inline to turn a **Recording** or **Transcript** into structured **Meeting Notes** and persisted evidence.

## 1. Resolve Inputs

Parse `$ARGUMENTS` for:
- Optional `[recording-or-transcript-path]` (local path to a **Recording** such as `.mp4`, `.mov`, `.mkv`, `.webm`, or a plain-text **Transcript** such as `.txt`, `.md`, `.rtf`).
- Optional `[notes-style]` matching a supported **Notes Style**: `Executive Summary` (default), `Detailed Notes`, `Action Items Focus`, or `Technical Minutes` (use `mcp__plugin_meeting-notes-helper_meeting-notes-helper__list_note_styles` if the user asks what **Notes Style** options exist).
- Optional language preference from the user's prompt (mapped to `output_language`).

If no file path was provided, ask the user for the path to their **Recording** or **Transcript**.

## 2. Check Provider and Transcription Configuration

Before running generation, inspect the masked configuration status by reading the MCP resource `meeting-notes://config/status` with `ReadMcpResourceTool` (server `meeting-notes-helper`).

- Never ask the user to paste, echo, or reveal raw secret values in conversation, and never display unmasked keys.
- Verify that a **Provider** `API Key` is configured (source is not `empty`).
- If the input is a **Recording**, verify that transcription credentials are configured (`Gemini Transcription Key` source is not `empty` for default `gemini-*` transcription, or `LLM_TRANSCRIBE_BASE_URL` / `LLM_TRANSCRIBE_API_KEY` are configured in the environment for OpenAI-compatible audio transcription).
- If required settings are missing:
  - Explain clearly which **Provider** or transcription setting is missing.
  - Guide the user to set the missing option in the plugin configuration (`llm_base_url`, `llm_api_key`, `llm_model`, `gemini_api_key`), export the corresponding environment variable (`LLM_API_KEY` or `OPENAI_API_KEY`, `GEMINI_API_KEY` or `GOOGLE_API_KEY`), or add it to `${CLAUDE_PLUGIN_DATA}/.env`, then retry.
  - Offer to verify connectivity with `mcp__plugin_meeting-notes-helper_meeting-notes-helper__test_llm_connection` once configured.

## 3. Generate Meeting Notes

Choose the path based on the input type:

### For a **Recording**
1. Call `mcp__plugin_meeting-notes-helper_meeting-notes-helper__recommend_capture_settings` with `recording_path` set to the **Recording** file path.
2. Review the returned `interval_seconds`, `max_frames`, duration, and `payload_budget_guidance`. Unless the user requested custom capture settings, pass those recommended `interval_seconds` and `max_frames` values into the next step.
3. Call `mcp__plugin_meeting-notes-helper_meeting-notes-helper__generate_meeting_notes` with:
   - `video_path`: the **Recording** file path
   - `notes_style`: the requested **Notes Style** (or `"Executive Summary"`)
   - `output_language`: the requested language (or `"English"`)
   - `interval_seconds` and `max_frames` from step 1

### For a **Transcript**
1. Skip `recommend_capture_settings`.
2. Call `mcp__plugin_meeting-notes-helper_meeting-notes-helper__generate_meeting_notes` with:
   - `transcript_path`: the **Transcript** file path
   - `notes_style`: the requested **Notes Style** (or `"Executive Summary"`)
   - `output_language`: the requested language (or `"English"`)

## 4. Present Takeaways and Saved Artifacts

- If any tool returns `"Error: ..."`, explain the failure clearly (for example missing audio track, unreadable file, or **Provider** authentication error) and suggest the concrete remediation without inventing results.
- Otherwise, parse the JSON payload from `generate_meeting_notes` and present:
  - Concise key takeaways, decisions, and action items from `markdown_notes`.
  - Saved artifact paths:
    - **Meeting Notes** Markdown: `minutes_path`
    - Rendered HTML **Meeting Notes**: `html_path`
    - Persisted evidence JSON: `evidence_path`
    - **Screenshots** directory and count: `screenshots_dir` (`screenshots_count`), when present.
- Remind the user they can ask grounded follow-up questions with `/meeting-notes-helper:meeting-chat` or export to Obsidian with `/meeting-notes-helper:export-obsidian`.
