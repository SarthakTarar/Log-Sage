"""Event loop factory for uvicorn on Windows.

psycopg's async mode can't run on the ProactorEventLoop that uvicorn uses on Windows, so local Windows
runs use `python -m app` (or `uvicorn ... --loop app.loop:selector_loop_factory`). Linux/Docker don't need it.
uvicorn calls a custom loop setting with no arguments and expects a new event loop back.
"""

import asyncio


def selector_loop_factory() -> asyncio.AbstractEventLoop:
    return asyncio.SelectorEventLoop()
