#!/bin/sh
# Non-blocking SessionStart hook that provisions an isolated uv virtualenv
# in ${CLAUDE_PLUGIN_DATA}/venv keyed on the SHA-256 hash of uv.lock.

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

if ! command -v uv >/dev/null 2>&1; then
    printf '%s\n' "Meeting Notes Helper: 'uv' is not installed or not on PATH. Install uv from https://docs.astral.sh/uv/getting-started/installation/ and restart Claude Code to provision the Python environment."
    exit 0
fi

LOCK_FILE="${PLUGIN_ROOT}/uv.lock"
if [ ! -f "${LOCK_FILE}" ]; then
    printf '%s\n' "Meeting Notes Helper: lockfile not found at ${LOCK_FILE}; skipping automatic environment provisioning."
    exit 0
fi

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

VENV_DIR="${PLUGIN_DATA}/venv"
MCP_BIN="${VENV_DIR}/bin/meeting-notes-mcp"
HASH_FILE="${VENV_DIR}/.lock-hash"

LOCK_HASH=$(compute_sha256 "${LOCK_FILE}") || LOCK_HASH=""
CURRENT_HASH=""
if [ -f "${HASH_FILE}" ]; then
    CURRENT_HASH=$(tr -d '[:space:]' < "${HASH_FILE}")
fi

if [ -x "${MCP_BIN}" ] && [ -n "${LOCK_HASH}" ] && [ "${LOCK_HASH}" = "${CURRENT_HASH}" ]; then
    exit 0
fi

if ! SYNC_OUTPUT=$(UV_PROJECT_ENVIRONMENT="${VENV_DIR}" uv sync --frozen --no-dev --project "${PLUGIN_ROOT}" 2>&1); then
    printf '%s\n' "Meeting Notes Helper: automatic Python environment setup failed (uv sync exited non-zero)."
    if [ -n "${SYNC_OUTPUT}" ]; then
        printf '%s\n' "${SYNC_OUTPUT}" >&2
    fi
    printf '%s\n' "Remediation: verify network access and run: UV_PROJECT_ENVIRONMENT=\"${VENV_DIR}\" uv sync --frozen --no-dev --project \"${PLUGIN_ROOT}\""
    exit 0
fi

if [ -n "${LOCK_HASH}" ]; then
    mkdir -p "${VENV_DIR}"
    printf '%s\n' "${LOCK_HASH}" > "${HASH_FILE}"
fi

exit 0
