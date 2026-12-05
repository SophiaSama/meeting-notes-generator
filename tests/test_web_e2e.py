"""Playwright live browser E2E tests for the modern Warm Editorial web workspace."""

from __future__ import annotations

from pathlib import Path
import socket
import threading
import time
from typing import Any

from PIL import Image
import pytest
import uvicorn

from meeting_notes.bootstrap import ProxyDefaults
from meeting_notes.notes import NotesService
from meeting_notes.pipeline import MeetingContext, PipelineService
from meeting_notes.themes import THEMES
from meeting_notes.video import VideoService
from meeting_notes.web import create_web_app
from tests.conftest import FakeLLMService

pytestmark = [pytest.mark.playwright, pytest.mark.e2e]

playwright_sync = pytest.importorskip(
    "playwright.sync_api",
    reason="playwright is required to run browser E2E tests",
)
sync_playwright = playwright_sync.sync_playwright

SCRATCH_DIR = Path(
    "/Users/ruiping/.gemini/antigravity/brain/04d8fa4a-1022-446a-9316-3191868daf23/scratch"
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _launch_browser(p: Any) -> Any:
    try:
        return p.chromium.launch(headless=True)
    except Exception:
        return p.chromium.launch(headless=True, channel="chrome")


class _E2EVideoService(VideoService):
    def __init__(self):
        pass

    def get_video_info(self, video_path: str) -> dict[str, Any]:
        return {"duration": 134.0, "resolution": "1280x720", "fps": 30.0}

    def extract_frames(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [{"base64_jpeg": "x" * 1024}]


class _E2EPipelineService(PipelineService):
    def __init__(self, screenshot_paths: list[str], html_export_path: str):
        self.llm_service = FakeLLMService(reply="ok")
        self.video_service = _E2EVideoService()
        self.notes_service = NotesService()
        self._screenshot_paths = screenshot_paths
        self._html_export_path = html_export_path

    def lookup_duplicate(self, video_path: Path) -> dict | None:
        return None

    def run_pipeline_safe(
        self,
        video_file,
        base_url,
        api_key,
        model,
        interval_seconds,
        max_frames,
        notes_style,
        output_language,
        transcript_file=None,
        reasoning_effort=None,
        progress=None,
        return_context=False,
        include_context=False,
    ):
        if progress:
            progress(0.15, desc="Extracting screenshots")
            time.sleep(0.03)
            progress(0.45, desc="Transcribing audio")
            time.sleep(0.03)
            progress(0.75, desc="Summarizing notes")
            time.sleep(0.03)

        notes_md = (
            "## Executive Summary\n\n"
            "- Approved Q4 architecture review and Warm Editorial workspace redesign.\n"
            "- Moved art-style Export Themes exclusively into Export Preview.\n\n"
            "## Action Items\n\n"
            "| Action Item | Owner |\n"
            "| :--- | :--- |\n"
            "| Audit current multi-agent architectures to map sequential dependencies and potential failure points | **AI Engineering Team** |\n"
            "| Implement validation gates and error-checking mechanisms between inter-agent handoffs | System Architect |\n"
            "| Benchmark multi-agent vs. single-agent performance across target use cases to measure actual quality gains | QA / Evaluation Team |\n"
        )
        frames = [
            {"base64_jpeg": Path(self._screenshot_paths[0]).read_text() if False else "", "time_str": "0:40"}
        ]
        # Build real standalone export HTML with NotesService
        import base64

        real_frames = []
        for idx, p_str in enumerate(self._screenshot_paths):
            b64 = base64.b64encode(Path(p_str).read_bytes()).decode("ascii")
            real_frames.append({"base64_jpeg": b64, "time_str": f"0:{(idx + 1) * 35:02d}"})

        html_notes = self.notes_service.build_html_notes(
            notes_md + "\n\n@@SCREENSHOT_1@@\n",
            real_frames,
            {"filename": "q4_architecture_sync.mp4", "duration_str": "2:14"},
            model or "gemini-4-argon",
        )
        thumbnails = [
            (self._screenshot_paths[0], "Screenshot 1 (0:35)"),
            (self._screenshot_paths[1], "Screenshot 2 (1:10)"),
        ]
        ctx = MeetingContext(
            markdown_notes=notes_md,
            transcript_evidence="[0:35] Alice: Let's ship the editorial workspace.\n[1:10] Bob: Confirmed.",
            meeting_title="Q4 Architecture Sync",
            source_type="video" if video_file else "transcript",
            model=model or "gemini-4-argon",
            output_language=output_language or "English",
        )
        if progress:
            progress(1.0, desc="Done!")
        if return_context or include_context:
            return thumbnails, notes_md, html_notes, self._html_export_path, ctx
        return thumbnails, notes_md, html_notes, self._html_export_path

    def query_meeting_safe(
        self,
        question: str,
        chat_history: list | None,
        meeting_context: dict | None,
        base_url: str,
        api_key: str,
        model: str,
        output_language: str | None = None,
        reasoning_effort: str | None = None,
        attachments: list | None = None,
    ) -> tuple[str, list[dict[str, str]]]:
        reply = (
            "**Action items** from the meeting:\n\n"
            "| Action Item | Owner |\n"
            "| :--- | :--- |\n"
            "| Audit multi-agent architectures | **AI Engineering Team** |\n"
            "| Implement validation gates | System Architect |\n"
        )
        history = [
            *(chat_history or []),
            {"role": "user", "content": question},
            {"role": "assistant", "content": reply},
        ]
        return reply, history


@pytest.fixture(scope="module")
def e2e_assets(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("web_e2e")
    shot1 = root / "shot1.jpg"
    shot2 = root / "shot2.jpg"
    Image.new("RGB", (640, 360), color=(46, 86, 128)).save(shot1, format="JPEG")
    Image.new("RGB", (640, 360), color=(112, 68, 92)).save(shot2, format="JPEG")

    recording = root / "q4_architecture_sync.mp4"
    recording.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")

    transcript = root / "standup.txt"
    transcript.write_text("[00:00:12] Alice: Quick transcript test.", encoding="utf-8")

    return {
        "screenshots": [str(shot1), str(shot2)],
        "recording": str(recording),
        "transcript": str(transcript),
        "html_export": str(root / "notes.html"),
    }


@pytest.fixture(scope="module")
def live_url(e2e_assets: dict[str, Any]) -> str:
    defaults = ProxyDefaults(
        base_url="http://fake-provider.local/v1",
        api_key="sk-web-e2e-secret",
        model="gemini-4-argon",
        reasoning_effort="none",
    )
    app = create_web_app(
        llm_service=FakeLLMService(reply="ok"),
        video_service=_E2EVideoService(),
        notes_service=NotesService(),
        pipeline_service=_E2EPipelineService(
            screenshot_paths=e2e_assets["screenshots"],
            html_export_path=e2e_assets["html_export"],
        ),
        defaults=defaults,
    )
    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)

    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = _launch_browser(p)
        try:
            yield b
        finally:
            b.close()


def test_color_scheme_toggle_persistence_and_cross_tab_sync(browser: Any, live_url: str):
    """Main UI follows OS color-scheme, persists explicit override, removes on system match, and syncs across tabs."""
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light")
    page1 = ctx.new_page()
    page2 = ctx.new_page()
    errors: list[str] = []
    page1.on("pageerror", lambda e: errors.append(str(e)))
    page2.on("pageerror", lambda e: errors.append(str(e)))

    try:
        page1.goto(live_url, wait_until="networkidle")
        page2.goto(live_url, wait_until="networkidle")
        page1.locator("#provider-pill.is-connected").wait_for(state="visible", timeout=5_000)
        page2.locator("#provider-pill.is-connected").wait_for(state="visible", timeout=5_000)

        # Main UI never carries data-art-theme
        assert page1.locator("[data-art-theme]").count() == 0
        assert page1.evaluate("() => document.querySelector('meta[name=\"color-scheme\"]').content") == "light dark"

        SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        page1.screenshot(path=str(SCRATCH_DIR / "web_light_empty.png"), full_page=True)

        # Toggle to dark (differs from OS light -> stored in localStorage and synced to page2)
        page1.locator("#theme-toggle-btn").click()
        page1.wait_for_function("() => document.querySelector('meta[name=\"color-scheme\"]').content === 'dark'")
        page2.wait_for_function("() => document.querySelector('meta[name=\"color-scheme\"]').content === 'dark'")
        assert page1.evaluate("() => localStorage.getItem('meeting-notes-color-scheme')") == "dark"

        # Reload preserves dark override
        page1.reload(wait_until="networkidle")
        assert page1.evaluate("() => document.querySelector('meta[name=\"color-scheme\"]').content") == "dark"

        # Toggle back to light (matches OS light -> removes localStorage override & resets meta to 'light dark')
        page1.locator("#theme-toggle-btn").click()
        page1.wait_for_function("() => document.querySelector('meta[name=\"color-scheme\"]').content === 'light dark'")
        assert page1.evaluate("() => localStorage.getItem('meeting-notes-color-scheme')") is None
        assert errors == []
    finally:
        ctx.close()


def test_full_editorial_flow_and_export_preview_art_themes(
    browser: Any,
    live_url: str,
    e2e_assets: dict[str, Any],
):
    """End-to-end flow: Provider dialog, Recording upload, generation, Chat, and iframe-isolated Export Preview."""
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="dark")
    page = ctx.new_page()
    errors: list[str] = []
    console_errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    try:
        page.goto(live_url, wait_until="networkidle")
        page.locator("#provider-pill.is-connected").wait_for(state="visible", timeout=5_000)
        SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

        # 1. Open Provider Settings dialog & test connection
        page.locator("#provider-pill").click()
        page.locator("#provider-dialog[open]").wait_for(state="visible", timeout=5_000)
        page.locator("#test-connection-btn").click()
        page.wait_for_function(
            "() => document.getElementById('test-connection-result').textContent.includes('✅')"
        )
        page.screenshot(path=str(SCRATCH_DIR / "web_provider_modal.png"))
        page.locator("#provider-dialog .modal-close-btn").click()
        page.locator("#provider-dialog").wait_for(state="hidden", timeout=5_000)

        # 2. Upload Recording & verify recommendation
        page.locator("#file-input").set_input_files(e2e_assets["recording"])
        page.locator("#active-file-card").wait_for(state="visible", timeout=5_000)
        assert "q4_architecture_sync.mp4" in page.locator("#active-file-name").inner_text()
        page.locator("#capture-details summary").click()
        page.locator("#capture-hint").wait_for(state="visible", timeout=5_000)

        # 3. Generate Meeting Notes & inspect clean rendered editorial notes + semantic table
        page.locator("#generate-btn").click()
        page.locator("#results-state").wait_for(state="visible", timeout=10_000)
        article_html = page.locator("#rendered-notes-article").inner_html()
        assert "Executive Summary" in article_html
        assert "theme-picker" not in article_html
        assert "<style" not in article_html.lower()
        assert page.locator("#rendered-notes-article table thead th").count() == 2
        assert page.locator("#rendered-notes-article table tbody tr").count() == 3
        page.screenshot(path=str(SCRATCH_DIR / "web_dark_notes.png"), full_page=True)

        # 4. Screenshots tab & Lightbox
        page.locator("#tab-btn-screenshots").click()
        page.locator("#screenshots-grid .shot-card").first.wait_for(state="visible", timeout=5_000)

        # 5. Meeting Chat starter prefill + submit (verifying table rendering inside chat too)
        page.locator("#tab-btn-chat").click()
        page.locator("#chat-starters .starter-chip").first.click()
        assert page.locator("#chat-input").input_value() == "What were the action items?"
        page.locator("#send-chat-btn").click()
        page.locator(".chat-msg-assistant").first.wait_for(state="visible", timeout=5_000)
        assert "AI Engineering Team" in page.locator(".chat-msg-assistant").first.inner_text()
        assert page.locator(".chat-msg-assistant table tbody tr").count() == 2
        page.screenshot(path=str(SCRATCH_DIR / "web_chat.png"), full_page=True)

        # 6. Export Preview modal: all 7 themes live INSIDE the iframe, never mutating the host page
        host_bg_before = page.evaluate("() => getComputedStyle(document.body).backgroundColor")
        page.locator("#export-preview-btn").click()
        page.locator("#export-preview-dialog[open]").wait_for(state="visible", timeout=5_000)
        assert page.locator("#export-theme-gallery .theme-card").count() == len(THEMES)

        frame = page.frame_locator("#export-preview-frame")
        frame.locator("body").wait_for(state="visible", timeout=5_000)

        # Switch to Yellow Cartoon + Auto (reproduces user's theme selection)
        page.locator('#export-theme-gallery .theme-card[data-theme-id="springfield-inspired"]').click()
        yellow_body = frame.locator('body[data-art-theme="springfield-inspired"]')
        yellow_body.wait_for(state="visible", timeout=5_000)
        assert page.locator("#export-preview-frame").get_attribute("src") is None
        assert page.locator("#export-preview-frame").get_attribute("srcdoc")
        assert page.locator("#export-preview-status").is_hidden()

        # Switch to Ink Wash + Dark
        page.locator('#export-preview-dialog [data-export-mode="dark"]').click()
        page.locator('#export-theme-gallery .theme-card[data-theme-id="ink-wash"]').click()
        ink_body = frame.locator('body[data-art-theme="ink-wash"][data-mode="dark"]')
        ink_body.wait_for(state="visible", timeout=5_000)
        assert frame.locator("table tbody tr").count() == 3
        ink_bg = ink_body.evaluate("el => getComputedStyle(el).backgroundColor")
        page.wait_for_timeout(200)
        page.screenshot(path=str(SCRATCH_DIR / "web_export_preview_inkwash.png"))

        # Switch to Hand-drawn Meadow + Light
        page.locator('#export-preview-dialog [data-export-mode="light"]').click()
        page.locator('#export-theme-gallery .theme-card[data-theme-id="ghibli-inspired"]').click()
        meadow_body = frame.locator('body[data-art-theme="ghibli-inspired"][data-mode="light"]')
        meadow_body.wait_for(state="visible", timeout=5_000)
        meadow_bg = meadow_body.evaluate("el => getComputedStyle(el).backgroundColor")
        page.wait_for_timeout(200)
        page.screenshot(path=str(SCRATCH_DIR / "web_export_preview_meadow.png"))

        assert ink_bg != meadow_bg
        host_bg_after = page.evaluate("() => getComputedStyle(document.body).backgroundColor")
        assert host_bg_before == host_bg_after
        assert page.locator("[data-art-theme]").count() == 0

        assert errors == []
        assert console_errors == []

        # Verify failed export fetch displays clear error status instead of blank white box
        page.route("**/api/sessions/*/export**", lambda route: route.fulfill(
            status=404,
            content_type="application/json",
            body='{"detail":"No Meeting Notes generated yet."}',
        ))
        page.locator('#export-theme-gallery .theme-card[data-theme-id="default"]').click()
        page.locator("#export-preview-status").wait_for(state="visible", timeout=5_000)
        assert "No Meeting Notes generated yet." in page.locator("#export-preview-status").inner_text()
        assert page.locator("#export-preview-frame").is_hidden()
        page.unroute("**/api/sessions/*/export**")
    finally:
        ctx.close()
