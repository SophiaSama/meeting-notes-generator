"""Backward-compatible root entrypoint shim for ``meeting_notes.ui``."""

from meeting_notes.ui import MeetingNotesApp, main

__all__ = ["MeetingNotesApp", "main"]


if __name__ == "__main__":
    main()
