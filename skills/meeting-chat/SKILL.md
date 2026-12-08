---
name: meeting-chat
description: Answer grounded follow-up questions in Meeting Chat using saved Meeting Notes, Transcript, and Screenshot evidence.
argument-hint: "[question]"
allowed-tools:
  - Read
  - ReadMcpResourceTool
  - ListMcpResourcesTool
  - mcp__plugin_meeting-notes-helper_meeting-notes-helper__get_latest_meeting_minutes
  - mcp__plugin_meeting-notes-helper_meeting-notes-helper__get_meeting_minutes
  - mcp__plugin_meeting-notes-helper_meeting-notes-helper__list_meeting_minutes
  - mcp__plugin_meeting-notes-helper_meeting-notes-helper__get_meeting_evidence
---

# Meeting Chat

Answer follow-up questions inline in **Meeting Chat** directly from saved **Meeting Notes**, persisted **Transcript** text, and **Screenshot** evidence—without making an extra **Provider** call.

## 1. Load Meeting Notes and Persisted Evidence

1. Identify the target meeting:
   - If the user names a specific meeting or `.minutes.md` file (or asks about an earlier meeting), call `mcp__plugin_meeting-notes-helper_meeting-notes-helper__list_meeting_minutes` (or read `meeting-notes://minutes/list` via `ReadMcpResourceTool`) to find the matching `minutes_file`, then call `mcp__plugin_meeting-notes-helper_meeting-notes-helper__get_meeting_minutes` and `mcp__plugin_meeting-notes-helper_meeting-notes-helper__get_meeting_evidence` with that `minutes_file`.
   - Otherwise, load the most recent meeting by calling `mcp__plugin_meeting-notes-helper_meeting-notes-helper__get_latest_meeting_minutes` (or reading `meeting-notes://minutes/latest`) and `mcp__plugin_meeting-notes-helper_meeting-notes-helper__get_meeting_evidence` (omitting `minutes_file`).
2. Handle missing data cleanly:
   - If no **Meeting Notes** exist yet, tell the user to run `/meeting-notes-helper:generate-notes` first.
   - If `get_meeting_evidence` returns `"Error: ..."`, tell the user what evidence file is missing and answer only from the available **Meeting Notes** without guessing unverified **Transcript** or **Screenshot** details.

## 2. Inspect Screenshots Directly When Visual Detail Matters

Examine the returned evidence JSON:
- `transcript_text`: full **Transcript** text for spoken discussion, decisions, and speaker quotes.
- `screenshots`: ordered list of **Screenshot** records containing `index`, `timestamp`, `image_path`, `ocr_text`, and `keywords`.

Whenever the user asks about a chart, diagram, table, code snippet, UI state, architecture drawing, or on-screen text—or when `ocr_text` is incomplete or ambiguous—call the `Read` tool directly on the relevant `image_path` file(s) from `screenshots` so you inspect the actual **Screenshot** pixels before answering.

## 3. Answer Inline in Meeting Chat

- If `$ARGUMENTS` contains a question, answer it directly using the loaded **Meeting Notes**, **Transcript**, and inspected **Screenshots**.
- Cite concrete **Transcript** details, timestamps, or **Screenshot** indices (`#1`, `#2`, etc.) to ground your answer.
- If the answer is not supported by the **Meeting Notes**, **Transcript**, or **Screenshots**, state clearly what is not covered rather than speculating.
- If `$ARGUMENTS` is empty, confirm which **Meeting Notes** file and evidence are loaded and invite the user to ask a question (for example: *"What were the action items?"* or *"Who owns what?"*).
