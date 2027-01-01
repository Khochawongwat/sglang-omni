#!/usr/bin/env python3
"""Live check: 16 requests cancelled early, 16 normal ones and 4 broken clips at once, then the same seeded audio as before."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import time
import wave
from pathlib import Path

import httpx


def wav_frames_and_sha(data: bytes) -> tuple[int, str]:
    with wave.open(io.BytesIO(data), "rb") as wf:
        frames = wf.getnframes()
    return frames, hashlib.sha256(data).hexdigest()


def synth_one(base_url: str, model: str, payload: dict) -> tuple[int, bytes]:
    r = httpx.post(
        f"{base_url}/v1/audio/speech",
        json={"model": model, "response_format": "wav", **payload},
        timeout=120.0,
    )
    return r.status_code, r.content


def run_live_abort(
    base_url: str,
    model: str,
    core_lst: Path,
    mixed_lst: Path,
    data_root: Path,
    out_path: Path,
) -> None:
    core_rows = [
        ln.strip().split("|")
        for ln in core_lst.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ][:5]
    mixed_rows = [
        ln.strip().split("|")
        for ln in mixed_lst.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    # Pick 16 long clips for abort wave and 16 distinct remaining clips for normal wave.
    long_rows = [r for r in mixed_rows if "long_" in r[2]]
    short_rows = [r for r in mixed_rows if "long_" not in r[2]]
    abort_rows = long_rows[:16]
    normal_rows = (long_rows[16:] + short_rows)[:16]
    assert len(abort_rows) == 16 and len(normal_rows) == 16

    def resolve_ref(rel: str) -> str:
        p = Path(rel)
        return str(p if p.is_absolute() else data_root / p)

    # 1. Pre-stress c=1 baseline (seed=1234, no ref).
    pre_sha: dict[str, tuple[int, str]] = {}
    for sid, _, _, text in core_rows:
        code, body = synth_one(base_url, model, {"input": text, "seed": 1234})
        assert code == 200, f"pre {sid} status={code}"
        frames, sha = wav_frames_and_sha(body)
        assert frames > 0
        pre_sha[sid] = (frames, sha)

    # 2. Concurrent wave: 16 aborting unseen + 16 normal unseen + 4 corrupt base64.
    def do_abort(idx: int, row: list[str]) -> str:
        _sid, ref_text, ref_rel, text = row
        read_timeout = 0.02 + (idx % 4) * 0.015
        timeout = httpx.Timeout(connect=5.0, read=read_timeout, write=5.0, pool=5.0)
        try:
            with httpx.stream(
                "POST",
                f"{base_url}/v1/audio/speech",
                json={
                    "model": model,
                    "input": text,
                    "ref_audio": resolve_ref(ref_rel),
                    "ref_text": ref_text,
                    "response_format": "wav",
                    "stream": True,
                    "seed": 1234,
                },
                timeout=timeout,
            ) as resp:
                for _chunk in resp.iter_bytes():
                    break
            return f"closed_early:{resp.status_code}"
        except httpx.TimeoutException:
            return "timeout_aborted"
        except httpx.HTTPError as exc:
            return f"http_aborted:{type(exc).__name__}"

    def do_normal(idx: int, row: list[str]) -> tuple[bool, int, int]:
        _sid, ref_text, ref_rel, text = row
        total = 0
        with httpx.stream(
            "POST",
            f"{base_url}/v1/audio/speech",
            json={
                "model": model,
                "input": text,
                "ref_audio": resolve_ref(ref_rel),
                "ref_text": ref_text,
                "response_format": "wav",
                "stream": True,
                "seed": 1234,
            },
            timeout=120.0,
        ) as resp:
            status = resp.status_code
            for chunk in resp.iter_bytes():
                total += len(chunk)
        return (status == 200 and total > 1000), status, total

    def do_corrupt(idx: int) -> int:
        r = httpx.post(
            f"{base_url}/v1/audio/speech",
            json={
                "model": model,
                "input": "Hello corrupt test.",
                "ref_audio": "data:audio/wav;base64,bm90YXdhdg==",
                "ref_text": "test",
                "response_format": "wav",
                "stream": True,
                "seed": 1234,
            },
            timeout=30.0,
        )
        return r.status_code

    t0 = time.perf_counter()
    abort_outcomes: list[str] = []
    normal_ok = 0
    normal_statuses: list[int] = []
    corrupt_statuses: list[int] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=36) as pool:
        afuts = [pool.submit(do_abort, i, r) for i, r in enumerate(abort_rows)]
        nfuts = [pool.submit(do_normal, i, r) for i, r in enumerate(normal_rows)]
        cfuts = [pool.submit(do_corrupt, i) for i in range(4)]
        for f in afuts:
            abort_outcomes.append(f.result())
        for f in nfuts:
            ok, st, _n = f.result()
            normal_statuses.append(st)
            if ok:
                normal_ok += 1
        for f in cfuts:
            corrupt_statuses.append(f.result())
    wave_wall_s = round(time.perf_counter() - t0, 3)

    # Brief settle for server-side abort cleanup, then verify health & post-abort parity.
    time.sleep(1.0)
    health_code = httpx.get(f"{base_url}/health", timeout=10.0).status_code

    matched = 0
    mismatches = []
    for sid, _, _, text in core_rows:
        code, body = synth_one(base_url, model, {"input": text, "seed": 1234})
        assert code == 200, f"post {sid} status={code}"
        frames, sha = wav_frames_and_sha(body)
        if sha == pre_sha[sid][1]:
            matched += 1
        else:
            mismatches.append(
                {"id": sid, "pre_frames": pre_sha[sid][0], "post_frames": frames}
            )

    corrupt_ok = all(400 <= s < 600 for s in corrupt_statuses) and (
        len(corrupt_statuses) == 4
    )
    passed = (
        health_code == 200
        and normal_ok == 16
        and corrupt_ok
        and matched == len(core_rows)
    )
    summary = {
        "wave_wall_s": wave_wall_s,
        "abort_n": len(abort_outcomes),
        "abort_outcomes": abort_outcomes,
        "normal_ok": f"{normal_ok}/16",
        "normal_statuses": normal_statuses,
        "corrupt_statuses": corrupt_statuses,
        "corrupt_clean_error": corrupt_ok,
        "health_code": health_code,
        "post_abort_c1_sha256_match": f"{matched}/{len(core_rows)}",
        "mismatches": mismatches,
        "passed": passed,
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not passed:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--core-lst", required=True)
    ap.add_argument("--mixed-lst", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_live_abort(args.base_url, args.model, Path(args.core_lst), Path(args.mixed_lst), Path(args.data_root), out_path)


if __name__ == "__main__":
    main()
