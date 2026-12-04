"""Measures how long a real server keeps generating after the client closes the stream.

Closing the HTTP stream is the protocol's cancel. This checks that the cancel reaches
the model: it starts a long reply, closes the stream, and polls the server's load
report until no request is running. The load report (`/v1/loads`) is specific to
SGLang, so this target works only against an SGLang server.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from pathlib import Path

import aiohttp

LONG_PROMPT = "Count from 1 to 2000 in words, one number per line."


async def _running(http: aiohttp.ClientSession, root: str) -> int:
    async with http.get(f"{root}/v1/loads") as response:
        response.raise_for_status()
        return sum(load["num_running_reqs"] for load in (await response.json())["loads"])


async def stop_once(http: aiohttp.ClientSession, chat: dict, close_after_ms: int) -> dict:
    root = chat["base_url"].removesuffix("/v1")
    body = {
        "model": chat["model"],
        "messages": [{"role": "user", "content": LONG_PROMPT}],
        "stream": True,
        "max_tokens": 4000,
    }
    chunks = 0
    async with http.post(f"{chat['base_url']}/chat/completions", json=body) as response:
        response.raise_for_status()
        first = None
        async for _ in response.content:
            chunks += 1
            first = first or time.monotonic()
            if time.monotonic() - first >= close_after_ms / 1000:
                break
        running_before = await _running(http, root)
    closed = time.monotonic()  # Leaving the block closed the connection.
    while await _running(http, root) > 0:
        if time.monotonic() - closed > 30:
            return {"running_before_close": running_before, "stop_ms": None, "chunks": chunks}
        await asyncio.sleep(0.005)
    return {
        "running_before_close": running_before,
        "stop_ms": (time.monotonic() - closed) * 1000,
        "chunks": chunks,
    }


async def run_stoptime(config: dict, repeats: int = 20, close_after_ms: int = 500) -> dict:
    chat = config["services"]["chat"]
    async with aiohttp.ClientSession() as http:
        trials = [await stop_once(http, chat, close_after_ms) for _ in range(repeats)]
    stops = [t["stop_ms"] for t in trials if t["stop_ms"] is not None]
    return {
        "model": chat["model"],
        "close_after_ms": close_after_ms,
        "requests": len(trials),
        "stopped": len(stops),
        "stop_ms": {
            "median": statistics.median(stops) if stops else None,
            "min": min(stops, default=None),
            "max": max(stops, default=None),
        },
        "trials": trials,
    }


def write_summary(result: dict, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "stoptime.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    return path
