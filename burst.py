"""burst.py <list>: 8 requests with a new 30 s clip and 8 text-only ones at the same moment. Prints every request."""
import asyncio, json, os, sys, time
from pathlib import Path

import httpx

LIST = Path(sys.argv[1])
LINES = [entry.split("|") for entry in LIST.read_text().splitlines()]

async def send(client, i, start):
    name, _, path, text = LINES[i]
    body = {"model": os.environ["MODEL"], "input": text, "response_format": "pcm", "stream": True, "seed": 1234 + i}
    if name.startswith("voice"):
        body["references"] = [{"audio_path": str(LIST.parent / path)}]
    await start.wait()
    began, times, played, stop = time.perf_counter(), [], 0.0, 0.0
    async with client.stream("POST", f"{os.environ['URL']}/v1/audio/speech", json=body) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            if chunk:
                now = (time.perf_counter() - began) * 1000
                if times:
                    stop = max(stop, now - played)
                played = max(played, now) + len(chunk) / 96  # 48 kHz, 16-bit: 96 bytes per ms
                times.append(now)
    assert times, f"{name} got no audio"
    return {"name": name, "longest_stop_ms": stop, "chunk_times_ms": times}

async def main():
    start = asyncio.Barrier(len(LINES))
    async with httpx.AsyncClient(timeout=180) as client:
        print(json.dumps(await asyncio.gather(*(send(client, i, start) for i in range(len(LINES))))))

asyncio.run(main())
