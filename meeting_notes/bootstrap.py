import asyncio
import logging
import os
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_RUNTIME_READY = False

DATA_DIR_ENV_VAR = "MEETING_NOTES_DATA_DIR"

BASE_URL_KEYS = (
    "CLAUDE_PLUGIN_OPTION_LLM_BASE_URL",
    "LLM_BASE_URL",
    "OPENAI_BASE_URL",
)
API_KEY_KEYS = (
    "CLAUDE_PLUGIN_OPTION_LLM_API_KEY",
    "LLM_API_KEY",
    "OPENAI_API_KEY",
)
MODEL_KEYS = (
    "CLAUDE_PLUGIN_OPTION_LLM_MODEL",
    "LLM_MODEL",
)
GEMINI_API_KEY_KEYS = (
    "CLAUDE_PLUGIN_OPTION_GEMINI_API_KEY",
    "LLM_TRANSCRIBE_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
)
OBSIDIAN_VAULT_PATH_KEYS = (
    "CLAUDE_PLUGIN_OPTION_OBSIDIAN_VAULT_PATH",
    "LLM_OBSIDIAN_VAULT_PATH",
)
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"


def data_dir() -> Path | None:
    """Return the configured plugin data directory, or ``None`` in standalone mode."""
    raw = os.getenv(DATA_DIR_ENV_VAR, "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def dotenv_path() -> Path:
    """Return the active ``.env`` path (isolated under ``MEETING_NOTES_DATA_DIR`` when set)."""
    configured = data_dir()
    if configured is not None:
        return configured / ".env"
    return Path.cwd() / ".env"


def artifacts_root() -> Path:
    """Return the root directory for runtime artifacts."""
    configured = data_dir()
    if configured is not None:
        return configured / "artifacts"
    return Path.cwd() / "artifacts"


def uploads_dir() -> Path:
    """Return the directory for staged Recording uploads."""
    return artifacts_root() / "uploads"


def transcripts_dir() -> Path:
    """Return the directory for generated Transcript files."""
    return artifacts_root() / "transcripts"


def minutes_dir() -> Path:
    """Return the directory for saved Meeting Notes and Screenshot folders."""
    return artifacts_root() / "meeting_minutes"


def html_output_dir() -> Path:
    """Return the directory for rendered HTML Meeting Notes."""
    if data_dir() is not None:
        return artifacts_root() / "html"
    return Path(tempfile.gettempdir())


def default_obsidian_vault_path() -> str:
    """Return the default Obsidian vault path from userConfig or shell/.env."""
    return env_first(*OBSIDIAN_VAULT_PATH_KEYS)


def setup_runtime_environment(*, force: bool = False) -> None:
    """Apply process-wide runtime setup and load the active ``.env`` file.

    When ``MEETING_NOTES_DATA_DIR`` is set, only ``<MEETING_NOTES_DATA_DIR>/.env``
    is loaded (never ``Path.cwd() / ".env"``). When unset, ``Path.cwd() / ".env"``
    is loaded for standalone mode.
    """
    global _RUNTIME_READY
    if force or not _RUNTIME_READY:
        log_level = os.getenv("LOG_LEVEL", "INFO").upper()
        logging.basicConfig(
            level=getattr(logging, log_level, logging.INFO),
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )

        # Keep Hugging Face inert: huggingface_hub is only a transitive Gradio
        # dependency. Must be set before Gradio/huggingface_hub are imported so the
        # hub never makes network calls. setdefault keeps any explicit override.
        for _hf_key, _hf_val in {
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "DISABLE_TELEMETRY": "1",
            "GRADIO_ANALYTICS_ENABLED": "False",
        }.items():
            os.environ.setdefault(_hf_key, _hf_val)

        if os.name == "nt":
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

            try:
                import asyncio.proactor_events as _proactor_events

                transport_cls = getattr(_proactor_events, "_ProactorBasePipeTransport", None)
                orig_cb = getattr(transport_cls, "_call_connection_lost", None) if transport_cls else None

                if callable(orig_cb) and not getattr(orig_cb, "_meeting_notes_patched", False):
                    def safe_call_connection_lost(self, exc):
                        try:
                            return orig_cb(self, exc)
                        except ConnectionResetError as e:
                            if getattr(e, "winerror", None) == 10054:
                                return
                            raise

                    setattr(safe_call_connection_lost, "_meeting_notes_patched", True)
                    setattr(transport_cls, "_call_connection_lost", safe_call_connection_lost)
            except Exception:
                pass

        _RUNTIME_READY = True

    load_dotenv(dotenv_path=dotenv_path(), override=False)


def env_first(*keys: str, default: str = "") -> str:
    """Return the first non-empty (stripped) environment variable from keys."""
    for key in keys:
        value = os.getenv(key)
        if value is not None and value.strip():
            return value.strip()
    return default


def first_set_key(*keys: str) -> str | None:
    """Return first non-empty (stripped) environment variable name from keys."""
    for key in keys:
        value = os.getenv(key)
        if value is not None and value.strip():
            return key
    return None


def mask_secret(value: str) -> str:
    """Return a masked representation safe for UI display."""
    if not value:
        return "(empty)"
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


@dataclass(frozen=True)
class ProxyDefaults:
    base_url: str
    api_key: str
    model: str
    reasoning_effort: str = "none"
    gemini_api_key: str = ""
    obsidian_vault_path: str = ""

    @classmethod
    def from_env(cls) -> "ProxyDefaults":
        from .llm import REASONING_EFFORT_NONE, normalize_reasoning_effort

        reasoning_effort = (
            normalize_reasoning_effort(env_first("LLM_REASONING_EFFORT"))
            or REASONING_EFFORT_NONE
        )
        return cls(
            base_url=env_first(*BASE_URL_KEYS, default=DEFAULT_BASE_URL),
            api_key=env_first(*API_KEY_KEYS),
            model=env_first(*MODEL_KEYS, default=DEFAULT_MODEL),
            reasoning_effort=reasoning_effort,
            gemini_api_key=env_first(*GEMINI_API_KEY_KEYS),
            obsidian_vault_path=default_obsidian_vault_path(),
        )

    def status_markdown(self) -> str:
        from .llm import LLMService

        base_url_src = first_set_key(*BASE_URL_KEYS) or "fallback"
        model_src = first_set_key(*MODEL_KEYS) or "fallback"
        api_key_src = first_set_key(*API_KEY_KEYS) or "empty"
        gemini_key_src = first_set_key(*GEMINI_API_KEY_KEYS) or "empty"
        vault_src = first_set_key(*OBSIDIAN_VAULT_PATH_KEYS) or "empty"
        effort_src = first_set_key("LLM_REASONING_EFFORT") or "fallback"
        extra_header_names = ", ".join(LLMService.extra_headers()) or "(none)"
        vault_display = self.obsidian_vault_path or "(not set)"
        data_dir_mode = DATA_DIR_ENV_VAR if data_dir() is not None else "standalone (cwd)"

        return textwrap.dedent(
            f"""
            Loaded defaults:
            - Base URL: {self.base_url} (source: {base_url_src})
            - Model: {self.model} (source: {model_src})
            - API Key: {mask_secret(self.api_key)} (source: {api_key_src})
            - Gemini Transcription Key: {mask_secret(self.gemini_api_key)} (source: {gemini_key_src})
            - Default Obsidian vault: {vault_display} (source: {vault_src})
            - Artifacts root: {artifacts_root()} (mode: {data_dir_mode})
            - Extra headers: {extra_header_names} (source: LLM_EXTRA_HEADERS)
            - Reasoning effort: {self.reasoning_effort} (source: {effort_src})
            """
        ).strip()
