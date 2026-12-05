"""Run the API locally: `python -m app` (works on Windows, Linux and macOS)."""

import sys

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        loop="app.loop:selector_loop_factory" if sys.platform == "win32" else "auto",
        reload="--reload" in sys.argv,
    )
