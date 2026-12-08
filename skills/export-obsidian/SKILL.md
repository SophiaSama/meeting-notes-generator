---
name: export-obsidian
description: Preview and export Meeting Notes, Screenshots, and distilled Meeting Chat FAQ to an Obsidian vault.
argument-hint: "[minutes-file] [vault-path]"
allowed-tools:
  - mcp__plugin_meeting-notes-helper_meeting-notes-helper__prepare_obsidian_export
  - mcp__plugin_meeting-notes-helper_meeting-notes-helper__export_to_obsidian
  - mcp__plugin_meeting-notes-helper_meeting-notes-helper__list_meeting_minutes
  - mcp__plugin_meeting-notes-helper_meeting-notes-helper__get_latest_meeting_minutes
---

# Export Meeting Notes to Obsidian

Safely preview an Obsidian export—including target folder, collision check, **Screenshot** count, and optional distilled **Meeting Chat** FAQ—before writing files to the vault.

## 1. Resolve Target Meeting Notes and Vault Path

Parse `$ARGUMENTS` for:
- Optional `[minutes-file]`: filename under `artifacts/meeting_minutes/` or absolute path to a `.minutes.md` file.
  - If omitted, call `mcp__plugin_meeting-notes-helper_meeting-notes-helper__list_meeting_minutes` to identify the latest saved `.minutes.md` file (or let the user pick if multiple meetings exist and the intended one is ambiguous).
- Optional `[vault-path]`: target Obsidian vault directory.
  - If `[vault-path]` was **not** provided by the user, **omit** `vault_path` when calling `prepare_obsidian_export` and `export_to_obsidian` so the MCP server uses the configured default (`obsidian_vault_path` in plugin configuration or `LLM_OBSIDIAN_VAULT_PATH`).
  - If the tool returns an error stating that no default vault path is configured, ask the user for the Obsidian vault path and retry.

## 2. Distill In-Session Meeting Chat Q&A and Preview Export

1. If you and the user had follow-up **Meeting Chat** Q&A about this meeting earlier in the current conversation, compile a concise digest of those questions and grounded answers and pass it via `chat_history` (for example as a list of `{"role": "user", "content": ...}` / `{"role": "assistant", "content": ...}` entries).
2. Always call `mcp__plugin_meeting-notes-helper_meeting-notes-helper__prepare_obsidian_export` first (this previews without writing any files):
   - Pass `minutes_file` (and `vault_path` only if explicitly provided).
   - Pass `chat_history` when in-session follow-up Q&A exists.
3. Present the preview payload clearly to the user:
   - Target vault and folder: `target_dir` (`folder_name`)
   - Planned files: `notes_filename`, `screenshot_count` **Screenshots**, and `faq_filename` (when `faq_markdown` is non-empty)
   - Collision status (`exists`): if `exists` is `true`, highlight a clear collision warning that the target folder already exists in the Obsidian vault
   - FAQ preview: show the distilled `faq_markdown` draft (if present) so the user can review, edit, or skip it.

## 3. Require Explicit Confirmation Before Overwriting and Export

- **Collision guard**: If `exists` is `true`, you MUST stop and ask the user for **explicit confirmation** before calling `export_to_obsidian` with `overwrite: true`. Never pass `overwrite: true` automatically.
- If `exists` is `false`, confirm with the user (or allow them to adjust or suppress the FAQ draft) before writing to the vault.
- Once confirmed, call `mcp__plugin_meeting-notes-helper_meeting-notes-helper__export_to_obsidian` with:
  - `minutes_file`
  - `vault_path` (omitted if using the configured default)
  - `faq_markdown`: pass the reviewed/confirmed `faq_markdown` from the preview (or `""` if the user chose to omit the FAQ) to avoid an unnecessary second **Provider** distillation call
  - `overwrite`: `true` only when the user explicitly confirmed overwriting an existing folder; otherwise `false`.
- Present the resulting exported paths (`target_dir`, `notes_path`, `faq_path`, `attachment_dir`, `screenshots_copied`) or any `"status": "conflict"` / `"Error: ..."` message.
