#!/usr/bin/env python3
"""Run a SeedTTS benchmark pass with arbitrary extra JSON fields (e.g. reference_mode=ref_continuation)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from benchmarks.benchmarker.runner import BenchmarkRunner, RunConfig
from benchmarks.dataset.seedtts import load_seedtts_samples
from benchmarks.metrics.performance import compute_speed_metrics
from benchmarks.runtime_metrics import ResourceMonitor
from benchmarks.tasks.tts import (
    make_tts_send_fn,
    save_generated_audio_metadata,
    save_speed_results,
    stream_outcome_collector,
)


async def run_pass(args: argparse.Namespace) -> None:
    samples = load_seedtts_samples(args.dataset_source)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"{args.base_url.rstrip('/')}/v1/audio/speech"
    gen_kwargs: dict[str, object] = {}
    if args.seed is not None:
        gen_kwargs["seed"] = args.seed
    if args.reference_mode is not None:
        gen_kwargs["reference_mode"] = args.reference_mode

    save_audio_dir = args.save_audio_dir
    if save_audio_dir is not None:
        Path(save_audio_dir).mkdir(parents=True, exist_ok=True)
    send_fn = make_tts_send_fn(
        args.model,
        api_url,
        response_format="pcm" if args.stream else "wav",
        stream=args.stream,
        no_ref_audio=args.no_ref_audio,
        no_ref_text=args.no_ref_text,
        save_audio_dir=save_audio_dir,
        **gen_kwargs,
    )
    runner = BenchmarkRunner(
        RunConfig(
            max_concurrency=args.concurrency,
            warmup=args.warmup,
            disable_tqdm=True,
        )
    )
    monitor = ResourceMonitor().start() if args.monitor else None
    try:
        if args.stream:
            async with stream_outcome_collector(api_url) as collect:
                outputs = await runner.run(samples, send_fn, after_send=collect)
        else:
            outputs = await runner.run(samples, send_fn)
    finally:
        resources = monitor.stop() if monitor is not None else None

    metrics = compute_speed_metrics(outputs, wall_clock_s=runner.wall_clock_s)
    metrics["wall_clock_s"] = runner.wall_clock_s
    if resources is not None and resources.get("available"):
        metrics["gpu_memory_peak_mib"] = resources["gpu_memory_used_mib"]["max"]
    else:
        metrics["gpu_memory_peak_mib"] = None
    cfg = {
        "model": args.model,
        "base_url": args.base_url,
        "meta": args.dataset_source,
        "dataset_source": args.dataset_source,
        "concurrency": args.concurrency,
        "warmup": args.warmup,
        "stream": args.stream,
        "seed": args.seed,
        "reference_mode": args.reference_mode,
        "no_ref_audio": args.no_ref_audio,
        "no_ref_text": args.no_ref_text,
    }

    save_speed_results(outputs, metrics, cfg, str(out_dir))
    save_generated_audio_metadata(outputs, samples, str(out_dir))
    print(
        json.dumps(
            {
                "output_dir": str(out_dir),
                "completed": metrics["completed_requests"],
                "failed": metrics["failed_requests"],
                "wall_clock_s": round(runner.wall_clock_s, 4),
                "throughput_qps": round(metrics["throughput_qps"], 4),
                "audio_throughput_s_per_s": round(
                    metrics["audio_throughput_s_per_s"], 4
                ),
                "audio_ttfp_p50_s": metrics.get("audio_ttfp_median_s"),
                "audio_ttfp_p95_s": metrics.get("audio_ttfp_p95_s"),
            }
        )
    )
    if metrics["failed_requests"] > 0:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-source", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--no-ref-audio", action="store_true")
    parser.add_argument("--no-ref-text", action="store_true")
    parser.add_argument("--reference-mode", default=None)
    parser.add_argument("--save-audio-dir", default=None)
    args = parser.parse_args()
    asyncio.run(run_pass(args))


if __name__ == "__main__":
    main()
