"""Start the upload frontend + backend API.

Local:
    python run_web_app.py
    open http://127.0.0.1:8000

Deployment platforms such as Render set PORT automatically; in that case the
app binds to 0.0.0.0 so it is reachable from outside the container.
"""
from __future__ import annotations

import os

import uvicorn


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST") or ("0.0.0.0" if os.getenv("PORT") else "127.0.0.1")
    reload = os.getenv("UVICORN_RELOAD", "false").strip().lower() in {"1", "true", "yes", "on"}
    uvicorn.run("app.web_server:api", host=host, port=port, reload=reload)
