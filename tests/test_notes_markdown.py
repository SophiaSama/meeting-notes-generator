"""Unit tests for GFM Markdown table parsing and export CSS table rules."""

from __future__ import annotations

from meeting_notes.notes import NotesService, extract_notes_preview_html
from meeting_notes.themes import build_export_css


def test_markdown_to_html_renders_contiguous_and_aligned_table():
    svc = NotesService()
    md = (
        "## Action Items\n\n"
        "| Action Item | Owner | Priority |\n"
        "| :--- | :---: | ---: |\n"
        "| Audit current multi-agent architectures | **AI Engineering Team** | `P0` |\n"
        "| Implement validation gates \\| handoffs | *System Architect* | 1 |\n"
    )
    rendered = svc.markdown_to_html(md)
    assert '<div tabindex="0" role="region" aria-label="Table" class="table-wrapper">' in rendered
    assert '<th scope="col" style="text-align:left">Action Item</th>' in rendered
    assert '<th scope="col" style="text-align:center">Owner</th>' in rendered
    assert '<th scope="col" style="text-align:right">Priority</th>' in rendered
    assert '<td style="text-align:center"><strong>AI Engineering Team</strong></td>' in rendered
    assert '<td style="text-align:right"><code>P0</code></td>' in rendered
    assert "Implement validation gates | handoffs" in rendered
    assert "<em>System Architect</em>" in rendered


def test_markdown_to_html_renders_blank_line_separated_table_rows():
    svc = NotesService()
    md = (
        "| Action Item | Owner |\n\n"
        "| :--- | :--- |\n\n"
        "| Audit current multi-agent architectures to map sequential dependencies and potential failure points | AI Engineering Team |\n\n"
        "| Implement validation gates and error-checking mechanisms between inter-agent handoffs | System Architect |\n\n"
        "| Benchmark multi-agent vs. single-agent performance across target use cases to measure actual quality gains | QA / Evaluation Team |\n"
    )
    rendered = svc.markdown_to_html(md)
    assert "<table>" in rendered
    assert rendered.count("<tbody>") == 1
    assert rendered.count("<tr>") == 4
    assert "QA / Evaluation Team" in rendered
    assert "<p>|" not in rendered


def test_markdown_to_html_keeps_non_table_pipe_line_as_paragraph():
    svc = NotesService()
    md = "Status: Open | Next review Friday\n\n- Follow up"
    rendered = svc.markdown_to_html(md)
    assert "<table" not in rendered
    assert "<p>Status: Open | Next review Friday</p>" in rendered


def test_build_html_notes_and_preview_preserve_table_and_export_css():
    svc = NotesService()
    md = (
        "## Action Items\n"
        "| Action Item | Owner |\n"
        "| :--- | :--- |\n"
        "| Finalize spec | Alice |\n"
    )
    full_html = svc.build_html_notes(
        md,
        [],
        {"filename": "sync.mp4", "duration_str": "1:00"},
        "gpt-4o-mini",
    )
    assert "<table>" in full_html
    assert "<th>" not in full_html  # uses <th scope="col">
    assert '<th scope="col"' in full_html
    assert ".table-wrapper" in build_export_css()

    preview = extract_notes_preview_html(full_html)
    assert "<table>" in preview
    assert "theme-picker" not in preview
