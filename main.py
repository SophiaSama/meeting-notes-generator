from meeting_notes.bootstrap import setup_runtime_environment

setup_runtime_environment()

from meeting_notes.web import MeetingNotesWebApp


def main() -> None:
    app = MeetingNotesWebApp()
    app.launch()


if __name__ == "__main__":
    main()
