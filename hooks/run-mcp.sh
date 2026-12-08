#!/bin/sh
# Defensive stdio MCP launcher that ensures ${CLAUDE_PLUGIN_DATA}/venv is
# synced against uv.lock before exec'ing meeting-notes-mcp.
# All diagnostics and uv output go to stderr so MCP JSON-RPC stdout stays clean.

set -e

if [ -n "${CLAUDE_PLUGIN_ROOT:-}" ]; then
    PLUGIN_ROOT="${CLAUDE_PLUGIN_ROOT}"
else
    SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
    PLUGIN_ROOT=$(CDPATH= cd -- "${SCRIPT_DIR}/.." && pwd)
fi

if [ -n "${CLAUDE_PLUGIN_DATA:-}" ]; then
    PLUGIN_DATA="${CLAUDE_PLUGIN_DATA}"
elif [ -n "${MEETING_NOTES_DATA_DIR:-}" ]; then
    PLUGIN_DATA="${MEETING_NOTES_DATA_DIR}"
else
    PLUGIN_DATA="${XDG_DATA_HOME:-${HOME:-/tmp}/.local/share}/meeting-notes-helper"
fi

LOCK_FILE="${PLUGIN_ROOT}/uv.lock"
VENV_DIR="${PLUGIN_DATA}/venv"
MCP_BIN="${VENV_DIR}/bin/meeting-notes-mcp"
HASH_FILE="${VENV_DIR}/.lock-hash"

compute_sha256() {
    target_file="$1"
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "${target_file}" | awk '{print $1}'
    elif command -v sha256sum >/dev/null 2>&1; then
        sha256sum "${target_file}" | awk '{print $1}'
    elif command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 "${target_file}" | awk '{print $NF}'
    else
        return 1
    fi
}

LOCK_HASH=""
if [ -f "${LOCK_FILE}" ]; then
    LOCK_HASH=$(compute_sha256 "${LOCK_FILE}") || LOCK_HASH=""
fi

CURRENT_HASH=""
if [ -f "${HASH_FILE}" ]; then
    CURRENT_HASH=$(tr -d '[:space:]' < "${HASH_FILE}")
fi

if [ ! -x "${MCP_BIN}" ] || [ -z "${LOCK_HASH}" ] || [ "${LOCK_HASH}" != "${CURRENT_HASH}" ]; then
    if ! command -v uv >/dev/null 2>&1; then
        printf '%s\n' "Meeting Notes Helper MCP error: 'uv' is not installed or not on PATH. Install uv from https://docs.astral.sh/uv/getting-started/installation/ and restart Claude Code." >&2
        exit 1
    fi

    if [ ! -f "${LOCK_FILE}" ]; then
        printf '%s\n' "Meeting Notes Helper MCP error: lockfile not found at ${LOCK_FILE}." >&2
        exit 1
    fi

    if ! UV_PROJECT_ENVIRONMENT="${VENV_DIR}" uv sync --frozen --no-dev --project "${PLUGIN_ROOT}" >&2; then
        printf '%s\n' "Meeting Notes Helper MCP error: failed to provision Python environment. Run manually: UV_PROJECT_ENVIRONMENT=\"${VENV_DIR}\" uv sync --frozen --no-dev --project \"${PLUGIN_ROOT}\"" >&2
        exit 1
    fi

    if [ -n "${LOCK_HASH}" ]; then
        mkdir -p "${VENV_DIR}"
        printf '%s\n' "${LOCK_HASH}" > "${HASH_FILE}"
    fi
fi

if [ ! -x "${MCP_BIN}" ]; then
    printf '%s\n' "Meeting Notes Helper MCP error: expected executable not found at ${MCP_BIN}." >&2
    exit 1
fi

exec "${MCP_BIN}" "$@"
