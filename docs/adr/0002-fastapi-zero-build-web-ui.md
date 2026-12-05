# FastAPI Zero-Build Web UI Replacing Gradio

Status: accepted

We replaced the Gradio user interface with a FastAPI-served zero-build web frontend (HTML, modern CSS, and ES Modules) rather than keeping Gradio or introducing a React + Vite build pipeline. Gradio's widget DOM and CSS overrides created persistent layout clutter and style leakage, while a Node-based frontend would break the pure-Python `uv` and Docker deployment workflow; `gradio` remains temporarily as a backend dependency in `pipeline.py` and `mcp_server.py` so this UI migration stays isolated from pipeline and MCP logic.
