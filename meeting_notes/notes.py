import re
import textwrap
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from meeting_notes.themes import (
    DEFAULT_THEME,
    MODE_ATTR,
    THEME_ATTR,
    build_export_css,
    build_export_picker_html,
    get_theme,
)


def _sync_select_selected(select_html: str, target_value: str) -> str:
    """Update ``selected`` attributes on ``<option>`` tags inside a ``<select>``."""
    def _replace_option(match: re.Match[str]) -> str:
        attrs = match.group(1)
        val_match = re.search(r'value=(["\'])(.*?)\1', attrs)
        clean_attrs = re.sub(r'\s+selected(?:\s*=\s*(?:"[^"]*"|\'[^\']*\'|[^\s>]+))?', "", attrs)
        if val_match and val_match.group(2) == target_value:
            clean_attrs = f"{clean_attrs} selected"
        return f"<option{clean_attrs}>"

    return re.sub(r"<option\b([^>]*)>", _replace_option, select_html, flags=re.IGNORECASE)


def retheme_exported_html(
    html_doc: str,
    theme: str = DEFAULT_THEME,
    mode: str = "auto",
    *,
    hide_picker: bool = False,
) -> str:
    """Apply ``theme`` and ``mode`` attributes and picker selection to exported HTML."""
    theme_id = get_theme(theme).id
    mode_val = mode if mode in ("auto", "light", "dark") else "auto"
    raw = html_doc or ""

    if not re.search(r"<body\b[^>]*>", raw, flags=re.IGNORECASE):
        mode_attr = f' {MODE_ATTR}="{mode_val}"' if mode_val in ("light", "dark") else ""
        picker = build_export_picker_html(theme_id)
        picker = re.sub(
            r'<select\b[^>]*aria-label="Mode"[^>]*>.*?</select>',
            lambda m: _sync_select_selected(m.group(0), mode_val),
            picker,
            flags=re.IGNORECASE | re.DOTALL,
        )
        hide_style = (
            "  <style>.theme-picker{display:none!important;}</style>\n"
            if hide_picker
            else ""
        )
        return (
            "<!DOCTYPE html>\n"
            '<html lang="en">\n'
            "<head>\n"
            '  <meta charset="utf-8">\n'
            '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '  <meta name="color-scheme" content="light dark">\n'
            "  <title>Meeting Notes</title>\n"
            f"  <style>{build_export_css()}</style>\n"
            f"{hide_style}"
            "</head>\n"
            f'<body {THEME_ATTR}="{theme_id}"{mode_attr}>\n'
            f"  {picker}\n"
            f"  {raw}\n"
            "</body>\n"
            "</html>"
        )

    def _update_body(match: re.Match[str]) -> str:
        attrs = match.group(1)
        attrs = re.sub(
            rf'\s*{re.escape(THEME_ATTR)}\s*=\s*(?:"[^"]*"|\'[^\']*\'|[^\s>]+)',
            "",
            attrs,
            flags=re.IGNORECASE,
        )
        attrs = re.sub(
            rf'\s*{re.escape(MODE_ATTR)}\s*=\s*(?:"[^"]*"|\'[^\']*\'|[^\s>]+)',
            "",
            attrs,
            flags=re.IGNORECASE,
        )
        attrs = attrs.strip()
        prefix = f" {attrs}" if attrs else ""
        mode_part = f' {MODE_ATTR}="{mode_val}"' if mode_val in ("light", "dark") else ""
        return f'<body{prefix} {THEME_ATTR}="{theme_id}"{mode_part}>'

    updated = re.sub(r"<body\b([^>]*)>", _update_body, raw, count=1, flags=re.IGNORECASE)
    updated = re.sub(
        r'<select\b[^>]*aria-label=["\']Theme["\'][^>]*>.*?</select>',
        lambda m: _sync_select_selected(m.group(0), theme_id),
        updated,
        flags=re.IGNORECASE | re.DOTALL,
    )
    updated = re.sub(
        r'<select\b[^>]*aria-label=["\']Mode["\'][^>]*>.*?</select>',
        lambda m: _sync_select_selected(m.group(0), mode_val),
        updated,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if hide_picker:
        hide_css = "<style>.theme-picker{display:none!important;}</style>"
        if re.search(r"</head>", updated, flags=re.IGNORECASE):
            updated = re.sub(r"</head>", f"  {hide_css}\n</head>", updated, count=1, flags=re.IGNORECASE)
        else:
            updated = f"{hide_css}\n{updated}"
    return updated


def extract_notes_preview_html(html_doc: str) -> str:
    """Extract clean semantic HTML body fragment for the main app's notes preview."""
    raw = html_doc or ""
    body_match = re.search(r"<body\b[^>]*>(.*?)</body>", raw, flags=re.IGNORECASE | re.DOTALL)
    fragment = body_match.group(1) if body_match else raw
    fragment = re.sub(r"<style\b[^>]*>.*?</style>", "", fragment, flags=re.IGNORECASE | re.DOTALL)
    fragment = re.sub(r"<script\b[^>]*>.*?</script>", "", fragment, flags=re.IGNORECASE | re.DOTALL)
    # Strip the embedded export theme-picker control (handles nested <select> cleanly).
    fragment = re.sub(
        r'<div\b[^>]*class=["\'][^"\']*\btheme-picker\b[^"\']*["\'][^>]*>.*?</div>',
        "",
        fragment,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return fragment.strip()


class NotesService:
    STYLE_GUIDES = {
        "Executive Summary": "Create a concise executive summary with key decisions, outcomes, and 3-5 action items.",
        "Detailed Notes": "Create comprehensive detailed notes covering all discussion points, context, and decisions.",
        "Action Items Focus": "Focus primarily on action items, owners, and next steps, grouped by priority.",
        "Technical Minutes": "Create formal meeting minutes with agenda items, motions, decisions, and technical details.",
    }

    @staticmethod
    def _split_table_row(line: str) -> list[str]:
        """Split a Markdown pipe-table row into trimmed cell strings, respecting escaped pipes."""
        raw = line.strip()
        if raw.startswith("|"):
            raw = raw[1:]
        if raw.endswith("|") and not raw.endswith("\\|"):
            raw = raw[:-1]

        cells: list[str] = []
        buf: list[str] = []
        i = 0
        while i < len(raw):
            ch = raw[i]
            if ch == "\\" and i + 1 < len(raw) and raw[i + 1] == "|":
                buf.append("|")
                i += 2
                continue
            if ch == "|":
                cells.append("".join(buf).strip())
                buf.clear()
            else:
                buf.append(ch)
            i += 1
        cells.append("".join(buf).strip())
        return cells

    @classmethod
    def _parse_table_alignments(cls, line: str) -> list[str | None] | None:
        """Return column alignments if ``line`` is a valid GFM table separator row, else None."""
        stripped = line.strip()
        if "|" not in stripped:
            return None
        cells = cls._split_table_row(stripped)
        if not cells:
            return None
        if len(cells) == 1 and not (stripped.startswith("|") and stripped.endswith("|")):
            return None
        alignments: list[str | None] = []
        for cell in cells:
            if not re.match(r"^:?-{1,}:?$", cell):
                return None
            if cell.startswith(":") and cell.endswith(":"):
                alignments.append("center")
            elif cell.startswith(":"):
                alignments.append("left")
            elif cell.endswith(":"):
                alignments.append("right")
            else:
                alignments.append(None)
        return alignments

    @staticmethod
    def inline_markdown(text: str) -> str:
        code_spans: list[str] = []

        def _stash_code(match: re.Match[str]) -> str:
            code_spans.append(f"<code>{match.group(1)}</code>")
            return f"\x00CODE{len(code_spans) - 1}\x00"

        text = re.sub(r"`([^`]+)`", _stash_code, text)
        text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
        for idx, snippet in enumerate(code_spans):
            text = text.replace(f"\x00CODE{idx}\x00", snippet)
        return text

    def _render_table_html(
        self,
        headers: list[str],
        alignments: list[str | None],
        rows: list[list[str]],
    ) -> str:
        col_count = len(headers)

        def _align_attr(idx: int) -> str:
            align = alignments[idx] if idx < len(alignments) else None
            return f' style="text-align:{align}"' if align else ""

        ths = "".join(
            f'<th scope="col"{_align_attr(idx)}>{self.inline_markdown(cell)}</th>'
            for idx, cell in enumerate(headers)
        )
        body_trs: list[str] = []
        for row in rows:
            padded = row[:col_count] + [""] * max(0, col_count - len(row))
            tds = "".join(
                f"<td{_align_attr(idx)}>{self.inline_markdown(cell)}</td>"
                for idx, cell in enumerate(padded)
            )
            body_trs.append(f"      <tr>{tds}</tr>")

        tbody_html = "\n".join(body_trs)
        return (
            '<div tabindex="0" role="region" aria-label="Table" class="table-wrapper">\n'
            "  <table>\n"
            "    <thead>\n"
            f"      <tr>{ths}</tr>\n"
            "    </thead>\n"
            "    <tbody>\n"
            f"{tbody_html}\n"
            "    </tbody>\n"
            "  </table>\n"
            "</div>"
        )

    def markdown_to_html(self, text: str) -> str:
        lines = text.replace("\r\n", "\n").split("\n")
        output = []
        in_list = False
        i = 0

        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            if stripped.startswith("<figure"):
                if in_list:
                    output.append("</ul>")
                    in_list = False
                output.append(line)
                i += 1
                continue

            # Detect GFM pipe table (contiguous or separated by a single blank line).
            if "|" in stripped and not stripped.startswith(("#", ">")):
                sep_idx = i + 1
                if sep_idx < len(lines) and lines[sep_idx].strip() == "":
                    sep_idx += 1
                alignments = (
                    self._parse_table_alignments(lines[sep_idx])
                    if sep_idx < len(lines)
                    else None
                )
                if alignments is not None:
                    headers = self._split_table_row(line)
                    if len(headers) == len(alignments) and (
                        len(headers) > 1 or (stripped.startswith("|") and stripped.endswith("|"))
                    ):
                        if in_list:
                            output.append("</ul>")
                            in_list = False
                        rows: list[list[str]] = []
                        k = sep_idx + 1
                        while k < len(lines):
                            row_line = lines[k]
                            row_stripped = row_line.strip()
                            if row_stripped == "":
                                if (
                                    k + 1 < len(lines)
                                    and "|" in lines[k + 1]
                                    and not lines[k + 1].lstrip().startswith(("#", ">"))
                                    and self._parse_table_alignments(lines[k + 1]) is None
                                ):
                                    k += 1
                                    continue
                                break
                            if "|" in row_stripped and not row_stripped.startswith(("#", ">")):
                                rows.append(self._split_table_row(row_line))
                                k += 1
                            else:
                                break
                        output.append(self._render_table_html(headers, alignments, rows))
                        i = k
                        continue

            if line.startswith("### "):
                if in_list:
                    output.append("</ul>")
                    in_list = False
                output.append(f"<h3>{self.inline_markdown(line[4:])}</h3>")
            elif line.startswith("## "):
                if in_list:
                    output.append("</ul>")
                    in_list = False
                output.append(f"<h2>{self.inline_markdown(line[3:])}</h2>")
            elif line.startswith("# "):
                if in_list:
                    output.append("</ul>")
                    in_list = False
                output.append(f"<h2>{self.inline_markdown(line[2:])}</h2>")
            elif line.startswith("> "):
                if in_list:
                    output.append("</ul>")
                    in_list = False
                content = self.inline_markdown(line[2:])
                output.append(f"<blockquote>{content}</blockquote>")
            elif re.match(r"^[-*] ", line) or re.match(r"^\d+\. ", line):
                if not in_list:
                    output.append("<ul>")
                    in_list = True
                content = re.sub(r"^[-*] ", "", line)
                content = re.sub(r"^\d+\. ", "", content)
                output.append(f"  <li>{self.inline_markdown(content)}</li>")
            elif stripped == "":
                if in_list:
                    output.append("</ul>")
                    in_list = False
                output.append("")
            else:
                if in_list:
                    output.append("</ul>")
                    in_list = False
                output.append(f"<p>{self.inline_markdown(line)}</p>")

            i += 1

        if in_list:
            output.append("</ul>")
        return "\n".join(output)

    def rewrite_screenshot_placeholders(
        self,
        markdown_notes: str,
        frames: list[dict],
        *,
        attachment_dir: str | Path = "attachment",
        filename_prefix: str = "screenshot",
        extension: str = ".jpg",
    ) -> str:
        """Replace @@SCREENSHOT_N@@ placeholders with URL-encoded Markdown image links."""
        prefix = (filename_prefix or "").strip() or "screenshot"
        ext = extension if extension.startswith(".") else f".{extension}"

        dir_posix = (
            Path(attachment_dir).as_posix().rstrip("/")
            if attachment_dir is not None
            else ""
        )
        encoded_dir = "" if dir_posix in ("", ".") else quote(dir_posix, safe="/")

        body = markdown_notes or ""
        for i, frame in enumerate(frames):
            raw_index = frame.get("index")
            idx = int(raw_index) if raw_index is not None else (i + 1)
            placeholder = f"@@SCREENSHOT_{idx}@@"

            encoded_filename = quote(f"{prefix}_{idx:02d}{ext}", safe="")
            rel_path = f"{encoded_dir}/{encoded_filename}" if encoded_dir else encoded_filename

            time_str = str(frame.get("time_str") or "").strip()
            caption = f"Screenshot at {time_str}" if time_str else f"Screenshot {idx}"
            img_md = f"![{caption}]({rel_path})\n\n*{caption}*"
            body = body.replace(placeholder, img_md)

        # Remove any leftover placeholders the model emitted without a matching frame.
        body = re.sub(r"@@SCREENSHOT_\d+@@", "", body)
        return body

    def build_markdown_notes(
        self,
        markdown_notes: str,
        frames: list[dict],
        info: dict,
        images_dir: Path,
        markdown_dir: Path,
        *,
        attachment_dir: str | Path | None = None,
        filename_prefix: str = "screenshot",
    ) -> str:
        """Save screenshots to disk and replace @@SCREENSHOT_N@@ placeholders with image links."""
        prefix = (filename_prefix or "").strip() or "screenshot"
        if attachment_dir is None:
            stem = info["filename"].rsplit(".", 1)[0]
            shot_dir = images_dir / stem
            rel_dir = shot_dir.relative_to(markdown_dir).as_posix()
        else:
            att_path = Path(attachment_dir)
            if att_path.is_absolute():
                shot_dir = att_path
                rel_dir = shot_dir.relative_to(markdown_dir).as_posix()
            else:
                shot_dir = Path(markdown_dir) / att_path
                rel_dir = att_path.as_posix()

        if frames:
            shot_dir.mkdir(parents=True, exist_ok=True)
            for i, frame in enumerate(frames):
                raw_index = frame.get("index")
                idx = int(raw_index) if raw_index is not None else (i + 1)
                image_path = shot_dir / f"{prefix}_{idx:02d}.jpg"
                frame["pil_image"].save(image_path, format="JPEG", quality=72)

        return self.rewrite_screenshot_placeholders(
            markdown_notes,
            frames,
            attachment_dir=rel_dir,
            filename_prefix=prefix,
        )

    def build_html_notes(
        self,
        markdown_notes: str,
        frames: list[dict],
        info: dict,
        model: str,
        theme: str = DEFAULT_THEME,
    ) -> str:
        theme_id = get_theme(theme).id
        title = info["filename"].rsplit(".", 1)[0].replace("_", " ").replace("-", " ")
        now = datetime.now().strftime("%B %d, %Y %H:%M")

        html_body = markdown_notes
        for i, frame in enumerate(frames):
            placeholder = f"@@SCREENSHOT_{i + 1}@@"
            img_tag = (
                f'<figure class="screenshot">'
                f'<img src="data:image/jpeg;base64,{frame["base64_jpeg"]}" '
                f'alt="Screenshot at {frame["time_str"]}">'
                f'<figcaption>Screenshot at {frame["time_str"]}</figcaption>'
                f"</figure>"
            )
            html_body = html_body.replace(placeholder, img_tag)

        html_body = re.sub(r"@@SCREENSHOT_\d+@@", "", html_body)
        html_body = self.markdown_to_html(html_body)

        return textwrap.dedent(
            f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>{title} - Meeting Notes</title>
  <style>{build_export_css()}</style>
</head>
<body {THEME_ATTR}="{theme_id}">
  {build_export_picker_html(theme_id)}
  <h1>{title}</h1>
  <div class="meta">
    Generated {now} &nbsp;.&nbsp; Model: {model}
    &nbsp;.&nbsp; Duration: {info['duration_str']}
    &nbsp;.&nbsp; {len(frames)} screenshots
  </div>
  {html_body}
</body>
</html>"""
        )
