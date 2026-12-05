"""Playwright browser E2E tests for the Export to Obsidian modal workflow."""

from __future__ import annotations

import base64
from datetime import datetime
import io
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
from typing import Any, Callable

from PIL import Image
import pytest
import uvicorn

from meeting_notes.bootstrap import ProxyDefaults
from meeting_notes.notes import NotesService
from meeting_notes.pipeline import PipelineService
from meeting_notes.video import VideoService
from meeting_notes.web import create_web_app
from tests.conftest import FakeLLMService, _write_fake_transcript

pytestmark = [pytest.mark.playwright, pytest.mark.e2e]

playwright_sync = pytest.importorskip(
    "playwright.sync_api",
    reason="playwright is required to run browser E2E tests",
)
sync_playwright = playwright_sync.sync_playwright
expect = playwright_sync.expect

_CANNED_NOTES = """# Q4 Platform Launch Sync

## Executive Summary
The team agreed to ship the Obsidian vault export workflow.
@@SCREENSHOT_1@@

## Decisions Made
- Preserve unrelated files on confirmed overwrite.

## Action Items
- **Alice**: finalize the export documentation.
@@SCREENSHOT_2@@
"""


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _launch_browser(p: Any) -> Any:
    try:
        return p.chromium.launch(headless=True)
    except Exception:
        return p.chromium.launch(headless=True, channel="chrome")


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _poll_until(
    page: Any,
    predicate: Callable[[], bool],
    *,
    timeout_ms: int = 10_000,
    interval_ms: int = 100,
    failure_msg: str = "Timed out waiting for condition",
) -> None:
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    while True:
        if predicate():
            return
        if time.monotonic() >= deadline:
            raise AssertionError(failure_msg)
        page.wait_for_timeout(interval_ms)


class _ObsidianUiFakeLLMService(FakeLLMService):
    """Stage-aware FakeLLMService supporting notes, title, FAQ, and Meeting Chat Q&A."""

    def __init__(self):
        super().__init__(reply=_CANNED_NOTES)
        self.qa_reply = "Alice owns finalizing the export documentation."
        self.faq_reply = "## FAQ\n\n### Who owns export docs?\nAlice owns the export documentation."

    def call_llm(self, messages, **kwargs):  # type: ignore[override]
        self.calls.append({"messages": messages, "kwargs": dict(kwargs)})
        stage = str(kwargs.get("stage") or "").lower()
        system_prompt = str(kwargs.get("system_prompt") or "").lower()
        if "faq" in stage or "faq" in system_prompt or "distill" in system_prompt:
            return self.faq_reply
        if stage == "meeting_qa" or "grounded meeting q&a" in system_prompt:
            return self.qa_reply
        return self.reply


class _ObsidianUiVideoService(VideoService):
    """Deterministic video service returning 2 PIL screenshots without ffmpeg/cv2."""

    def __init__(self):
        pass

    def get_video_info(self, video_path: str) -> dict[str, Any]:
        return {
            "filename": Path(video_path).name,
            "duration": 120.0,
            "duration_str": "2:00",
            "size_mb": "0.10",
            "resolution": "1280x720",
            "fps": 30.0,
        }

    def sample_frame_bytes(self, *args: Any, **kwargs: Any) -> list[int]:
        return []

    def extract_frames(self, video_path: str, interval_seconds: int, max_frames: int):
        img1 = Image.new("RGB", (320, 180), color=(40, 80, 140))
        img2 = Image.new("RGB", (320, 180), color=(90, 50, 120))
        return [
            {
                "index": 1,
                "time_seconds": 2,
                "time_str": "0:02",
                "pil_image": img1,
                "base64_jpeg": _pil_to_b64(img1),
                "ocr_text": "",
                "ocr_keywords": [],
            },
            {
                "index": 2,
                "time_seconds": 4,
                "time_str": "0:04",
                "pil_image": img2,
                "base64_jpeg": _pil_to_b64(img2),
                "ocr_text": "",
                "ocr_keywords": [],
            },
        ]

    def transcribe_video_chunked(self, video_path: str, **kwargs: Any) -> dict[str, Any]:
        return _write_fake_transcript(video_path)


def _fill_chat_and_send(page: Any, question: str) -> None:
    page.get_by_role("tab", name="Meeting Chat").click()
    chat_box = page.locator("#chat-input")
    chat_box.fill(question)
    page.locator("#send-chat-btn").click()


def _open_obsidian_dialog(page: Any) -> None:
    dialog = page.locator("#obsidian-dialog")
    if dialog.is_visible():
        return
    page.locator("#export-obsidian-btn").click()
    dialog.wait_for(state="visible", timeout=10_000)


def _close_obsidian_dialog(page: Any) -> None:
    dialog = page.locator("#obsidian-dialog")
    if dialog.is_visible():
        page.locator("[data-close-dialog='obsidian-dialog']").click()
        dialog.wait_for(state="hidden", timeout=5_000)


def _generate_notes_via_upload(page: Any, is_recording: bool, file_path: str) -> None:
    tab_btn = page.locator("#source-tab-recording" if is_recording else "#source-tab-transcript")
    tab_btn.click()
    file_input = page.locator("#file-input")
    file_input.set_input_files(file_path)
    expect(page.locator("#active-file-card")).to_be_visible(timeout=10_000)
    expect(page.locator("#active-file-name")).to_contain_text(Path(file_path).name, timeout=10_000)

    gen_btn = page.locator("#generate-btn")
    gen_btn.click()
    page.locator("#results-state").wait_for(state="visible", timeout=20_000)
    page.locator("#rendered-notes-article h1, #rendered-notes-article h2").first.wait_for(
        state="visible", timeout=10_000
    )
    expect(gen_btn).to_be_enabled(timeout=10_000)


@pytest.fixture(scope="module")
def live_obsidian_server(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("obsidian_ui_e2e")
    work_dir = root / "work"
    work_dir.mkdir()
    prev_cwd = Path.cwd()
    os.chdir(work_dir)

    dummy_recording = root / "q4_sync.mp4"
    dummy_recording.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")

    dummy_transcript = root / "q4_transcript.txt"
    dummy_transcript.write_text("Transcript content for Q4 Platform Launch Sync.", encoding="utf-8")

    defaults = ProxyDefaults(
        base_url="http://fake-provider.local/v1",
        api_key="sk-obsidian-ui-e2e-key",
        model="test-obsidian-ui-model",
        reasoning_effort="none",
    )

    llm = _ObsidianUiFakeLLMService()
    video = _ObsidianUiVideoService()
    notes = NotesService()
    pipeline = PipelineService(llm, video, notes)
    app = create_web_app(
        llm_service=llm,
        video_service=video,
        notes_service=notes,
        pipeline_service=pipeline,
        defaults=defaults,
    )

    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                break
        except OSError:
            time.sleep(0.05)

    try:
        yield {
            "url": url,
            "recording": str(dummy_recording),
            "transcript": str(dummy_transcript),
        }
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        os.chdir(prev_cwd)


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = _launch_browser(p)
        try:
            yield b
        finally:
            b.close()


def test_obsidian_panel_guarded_initially_and_unlocked_after_generation(
    browser, live_obsidian_server: dict[str, Any]
):
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    try:
        page.goto(live_obsidian_server["url"], wait_until="domcontentloaded")
        page.locator("#empty-state").wait_for(state="visible", timeout=10_000)

        expect(page.locator("#export-obsidian-btn")).not_to_be_visible()
        expect(page.locator("#obsidian-prepare-btn")).not_to_be_visible()

        _generate_notes_via_upload(page, False, live_obsidian_server["transcript"])
        _open_obsidian_dialog(page)

        expect(page.locator("#obsidian-vault-path")).to_be_visible()
        expect(page.locator("#obsidian-browse-btn")).to_be_visible()
        expect(page.locator("#obsidian-prefix-input")).to_be_visible()
        prepare_btn = page.locator("#obsidian-prepare-btn")
        expect(prepare_btn).to_be_visible()
        expect(prepare_btn).to_be_enabled()
        expect(page.locator("#obsidian-confirm-btn")).not_to_be_visible()
        expect(page.locator("#obsidian-cancel-btn")).not_to_be_visible()
        expect(page.locator("#obsidian-faq-input")).not_to_be_visible()
        assert errors == []
    finally:
        context.close()


def test_browse_button_populates_vault_and_handles_headless_fallback_in_browser(
    browser, live_obsidian_server: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    vault = tmp_path / "PickedVault"
    vault.mkdir()

    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    try:
        page.goto(live_obsidian_server["url"], wait_until="domcontentloaded")
        _generate_notes_via_upload(page, False, live_obsidian_server["transcript"])
        _open_obsidian_dialog(page)

        vault_input = page.locator("#obsidian-vault-path")
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=f"{vault}/\n", stderr=""),
        )
        page.locator("#obsidian-browse-btn").click()
        expect(vault_input).to_have_value(str(vault), timeout=10_000)

        def raise_timeout(*args, **kwargs):
            raise subprocess.TimeoutExpired(["osascript"], 60)

        monkeypatch.setattr(subprocess, "run", raise_timeout)
        page.locator("#obsidian-browse-btn").click()
        expect(page.locator("#obsidian-status")).to_contain_text(
            re.compile(r"manually", re.I), timeout=10_000
        )
        expect(vault_input).to_have_value(str(vault))
        assert errors == []
    finally:
        context.close()


def test_recording_chat_prepare_edit_faq_and_confirm_export(
    browser, live_obsidian_server: dict[str, Any], tmp_path: Path
):
    vault = tmp_path / "RecordingVault"
    vault.mkdir()

    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    try:
        page.goto(live_obsidian_server["url"], wait_until="domcontentloaded")
        _generate_notes_via_upload(page, True, live_obsidian_server["recording"])

        _fill_chat_and_send(page, "Who owns export docs?")
        page.get_by_text("Alice owns finalizing the export documentation.", exact=False).first.wait_for(
            state="visible", timeout=10_000
        )

        _open_obsidian_dialog(page)
        page.locator("#obsidian-vault-path").fill(str(vault))
        page.locator("#obsidian-prefix-input").fill("q4 slide")
        page.locator("#obsidian-prepare-btn").click()

        faq_box = page.locator("#obsidian-faq-input")
        faq_box.wait_for(state="visible", timeout=10_000)
        expect(faq_box).to_have_value(re.compile(r"Who owns export docs", re.I), timeout=10_000)

        edited_faq = "## Edited Browser FAQ\n\n### Owner\nAlice."
        faq_box.fill(edited_faq)

        confirm_btn = page.locator("#obsidian-confirm-btn")
        confirm_btn.wait_for(state="visible", timeout=10_000)
        confirm_btn.click()

        def _exported() -> bool:
            dirs = [p for p in vault.iterdir() if p.is_dir()]
            if len(dirs) != 1:
                return False
            d = dirs[0]
            return (
                (d / f"{d.name}.md").is_file()
                and (d / f"{d.name} - FAQ.md").is_file()
                and (d / "attachment" / "q4 slide_01.jpg").is_file()
                and (d / "attachment" / "q4 slide_02.jpg").is_file()
            )

        _poll_until(page, _exported, failure_msg="Obsidian Recording export did not complete")
        tdir = [p for p in vault.iterdir() if p.is_dir()][0]
        notes_md = (tdir / f"{tdir.name}.md").read_text(encoding="utf-8")
        assert "attachment/q4%20slide_01.jpg" in notes_md
        assert "attachment/q4%20slide_02.jpg" in notes_md
        assert (tdir / f"{tdir.name} - FAQ.md").read_text(encoding="utf-8").strip() == edited_faq

        _close_obsidian_dialog(page)
        page.get_by_role("tab", name="Rendered Meeting Notes").click()
        article = page.locator("#rendered-notes-article")
        article.wait_for(state="visible", timeout=5_000)
        assert "Executive Summary" in article.inner_text()
        assert errors == []
    finally:
        context.close()


def test_transcript_only_empty_chat_omits_faq_and_attachment_dir(
    browser, live_obsidian_server: dict[str, Any], tmp_path: Path
):
    vault = tmp_path / "TranscriptVault"
    vault.mkdir()

    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    try:
        page.goto(live_obsidian_server["url"], wait_until="domcontentloaded")
        _generate_notes_via_upload(page, False, live_obsidian_server["transcript"])
        _open_obsidian_dialog(page)

        page.locator("#obsidian-vault-path").fill(str(vault))
        page.locator("#obsidian-prepare-btn").click()

        confirm_btn = page.locator("#obsidian-confirm-btn")
        confirm_btn.wait_for(state="visible", timeout=10_000)
        expect(page.locator("#obsidian-faq-input")).not_to_be_visible()
        confirm_btn.click()

        def _exported() -> bool:
            dirs = [p for p in vault.iterdir() if p.is_dir()]
            return len(dirs) == 1 and (dirs[0] / f"{dirs[0].name}.md").is_file()

        _poll_until(page, _exported, failure_msg="Transcript-only export did not complete")
        tdir = [p for p in vault.iterdir() if p.is_dir()][0]
        assert not (tdir / "attachment").exists()
        assert not (tdir / f"{tdir.name} - FAQ.md").exists()
        assert errors == []
    finally:
        context.close()


def test_collision_warning_cancel_then_confirm_overwrite_preserves_user_file(
    browser, live_obsidian_server: dict[str, Any], tmp_path: Path
):
    vault = tmp_path / "CollisionVault"
    vault.mkdir()
    folder_name = f"{datetime.now().strftime('%Y-%m-%d')} Q4 Platform Launch Sync"
    tdir = vault / folder_name
    tdir.mkdir()
    existing_note = tdir / f"{folder_name}.md"
    existing_note.write_text("OLD_NOTES", encoding="utf-8")
    user_file = tdir / "personal_notes.md"
    user_file.write_text("Keep me untouched", encoding="utf-8")

    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    try:
        page.goto(live_obsidian_server["url"], wait_until="domcontentloaded")
        _generate_notes_via_upload(page, False, live_obsidian_server["transcript"])
        _open_obsidian_dialog(page)

        page.locator("#obsidian-vault-path").fill(str(vault))
        page.locator("#obsidian-prepare-btn").click()

        warning_box = page.locator("#obsidian-warning")
        warning_box.wait_for(state="visible", timeout=10_000)
        expect(warning_box).to_contain_text(
            re.compile(r"already exists|overwrite", re.I),
            timeout=10_000,
        )
        confirm_btn = page.locator("#obsidian-confirm-btn")
        confirm_btn.wait_for(state="visible", timeout=10_000)

        page.locator("#obsidian-cancel-btn").click()
        confirm_btn.wait_for(state="hidden", timeout=10_000)
        assert existing_note.read_text(encoding="utf-8") == "OLD_NOTES"
        assert user_file.read_text(encoding="utf-8") == "Keep me untouched"

        page.locator("#obsidian-prepare-btn").click()
        warning_box.wait_for(state="visible", timeout=10_000)
        confirm_btn.wait_for(state="visible", timeout=10_000)
        confirm_btn.click()

        _poll_until(
            page,
            lambda: "The team agreed to ship" in existing_note.read_text(encoding="utf-8"),
            failure_msg="Overwrite export did not update notes file",
        )
        confirm_btn.wait_for(state="hidden", timeout=10_000)
        assert user_file.read_text(encoding="utf-8") == "Keep me untouched"
        assert errors == []
    finally:
        context.close()


def test_reset_and_new_generation_clear_pending_export(
    browser, live_obsidian_server: dict[str, Any], tmp_path: Path
):
    vault = tmp_path / "ResetVault"
    vault.mkdir()

    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    try:
        page.goto(live_obsidian_server["url"], wait_until="domcontentloaded")
        _generate_notes_via_upload(page, True, live_obsidian_server["recording"])
        _open_obsidian_dialog(page)

        page.locator("#obsidian-vault-path").fill(str(vault))
        page.locator("#obsidian-prepare-btn").click()
        confirm_btn = page.locator("#obsidian-confirm-btn")
        confirm_btn.wait_for(state="visible", timeout=10_000)
        _close_obsidian_dialog(page)

        _generate_notes_via_upload(page, False, live_obsidian_server["transcript"])
        expect(page.locator("#tab-btn-screenshots")).not_to_be_visible()
        _open_obsidian_dialog(page)
        confirm_btn.wait_for(state="hidden", timeout=10_000)
        assert list(vault.iterdir()) == []

        page.locator("#obsidian-vault-path").fill(str(vault))
        page.locator("#obsidian-prepare-btn").click()
        confirm_btn.wait_for(state="visible", timeout=10_000)
        _close_obsidian_dialog(page)

        page.locator("#reset-btn").click()
        page.locator("#empty-state").wait_for(state="visible", timeout=10_000)
        assert list(vault.iterdir()) == []
        assert errors == []
    finally:
        context.close()
