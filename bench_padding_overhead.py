#!/usr/bin/env python3
"""Measure mixed-length AudioVAEV2 padded-batch vs unpadded-serial encoding overhead."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import librosa
import soundfile as sf
import torch

from sglang_omni.models.voxcpm_common.audio_vae import AudioVAEV2, DEFAULT_ENCODER_CHUNK_SAMPLES
from sglang_omni.models.voxcpm_common.weights import load_audiovae_checkpoint

SNAPSHOT = Path(
    "/root/.cache/huggingface/hub/models--openbmb--VoxCPM2/snapshots/7936080b41163874f38610f46f438e2c0757f9fd"
)
OUT_JSON = Path("/work/out_checks/padding_overhead.json")
SAMPLE_RATE = 16000


def load_clip_16k(path: Path) -> torch.Tensor:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=SAMPLE_RATE)
    return torch.from_numpy(mono).unsqueeze(0).to(device="cuda", dtype=torch.float32)


def pick_short_clips(clips_dir: Path, n: int) -> list[tuple[Path, torch.Tensor]]:
    cands: list[tuple[float, Path, torch.Tensor]] = []
    for p in sorted(clips_dir.glob("*.wav")):
        info = sf.info(str(p))
        dur = info.frames / float(info.samplerate)
        if 2.0 <= dur <= 4.0:
            cands.append((abs(dur - 3.0), p, load_clip_16k(p)))
        if len(cands) >= n:
            break
    assert len(cands) >= n, f"Need {n} short clips (2-4 s), found {len(cands)}"
    return [(p, w) for _, p, w in cands[:n]]


def pick_long_clips(clips_dir: Path, n: int) -> list[tuple[Path, torch.Tensor]]:
    paths = sorted(clips_dir.glob("*_long_30s.wav"))
    assert len(paths) >= n, f"Need {n} 30 s clips, found {len(paths)}"
    return [(p, load_clip_16k(p)) for p in paths[:n]]


def pad_batch(clips: list[torch.Tensor]) -> torch.Tensor:
    max_len = max(int(w.shape[-1]) for w in clips)
    batch = torch.zeros((len(clips), max_len), device=clips[0].device, dtype=clips[0].dtype)
    for i, w in enumerate(clips):
        batch[i, : w.shape[-1]] = w[0]
    return batch


def measure_strategy(fn, baseline_alloc_mib: float, warmup: int = 3, iters: int = 10) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    times_ms: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times_ms.append(ev0.elapsed_time(ev1))
    peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    peak_res_mib = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
    return {
        "median_ms": round(statistics.median(times_ms), 3),
        "min_ms": round(min(times_ms), 3),
        "max_ms": round(max(times_ms), 3),
        "peak_alloc_mib": round(peak_alloc_mib, 1),
        "peak_reserved_mib": round(peak_res_mib, 1),
        "scratch_alloc_mib": round(max(0.0, peak_alloc_mib - baseline_alloc_mib), 1),
    }


def main() -> None:
    cfg = json.loads((SNAPSHOT / "config.json").read_text())
    vae = AudioVAEV2(config=cfg["audio_vae_config"])
    load_audiovae_checkpoint(vae, str(SNAPSHOT), map_location="cpu", strict=True)
    vae = vae.to(device="cuda", dtype=torch.float32).eval()
    vae.optimize_for_inference(cast_decoder_bf16=True)

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline_alloc_mib = torch.cuda.memory_allocated() / (1024.0 * 1024.0)

    short_items = pick_short_clips(Path("/work/data/clips"), 8)
    long_items = pick_long_clips(Path("/work/data/clips"), 4)

    single_short = measure_strategy(
        lambda: vae.encode(short_items[0][1], SAMPLE_RATE),
        baseline_alloc_mib,
        warmup=5,
        iters=20,
    )
    single_long_chunked = measure_strategy(
        lambda: vae.encode(long_items[0][1], SAMPLE_RATE),
        baseline_alloc_mib,
        warmup=5,
        iters=20,
    )
    single_long_unchunked = measure_strategy(
        lambda: vae.encode(
            long_items[0][1],
            SAMPLE_RATE,
            chunk_samples=max(vae.encoder_chunk_size, int(long_items[0][1].shape[-1])),
        ),
        baseline_alloc_mib,
        warmup=5,
        iters=20,
    )

    compositions = [
        (
            "extreme_mixed_7short_1long",
            short_items[:7] + long_items[:1],
        ),
        (
            "balanced_mixed_4short_4long",
            short_items[:4] + long_items[:4],
        ),
        (
            "uniform_short_8short",
            short_items[:8],
        ),
    ]

    results: dict[str, object] = {
        "voxcpm2_sha": SNAPSHOT.name,
        "gpu": torch.cuda.get_device_name(0),
        "default_chunk_samples": DEFAULT_ENCODER_CHUNK_SAMPLES,
        "allow_tf32": {
            "cuda_matmul": torch.backends.cuda.matmul.allow_tf32,
            "cudnn": torch.backends.cudnn.allow_tf32,
        },
        "baseline_model_alloc_mib": round(baseline_alloc_mib, 1),
        "single_short": {
            "dur_s": round(short_items[0][1].shape[-1] / SAMPLE_RATE, 3),
            **single_short,
        },
        "single_long_chunked_10s": {
            "dur_s": round(long_items[0][1].shape[-1] / SAMPLE_RATE, 3),
            **single_long_chunked,
        },
        "single_long_unchunked": {
            "dur_s": round(long_items[0][1].shape[-1] / SAMPLE_RATE, 3),
            **single_long_unchunked,
        },
        "compositions": {},
    }

    for name, items in compositions:
        clips = [w for _, w in items]
        durs = [round(int(w.shape[-1]) / SAMPLE_RATE, 3) for w in clips]
        real_audio_s = sum(durs)
        max_len = max(int(w.shape[-1]) for w in clips)
        padded_audio_s = len(clips) * (max_len / SAMPLE_RATE)
        padding_waste_pct = (padded_audio_s - real_audio_s) / padded_audio_s * 100.0
        batch = pad_batch(clips)

        strategies = {
            "padded_batch_unchunked": (
                lambda b=batch, ml=max_len: vae.encode(
                    b, SAMPLE_RATE, chunk_samples=max(vae.encoder_chunk_size, ml)
                ),
                True,
            ),
            "padded_batch_chunked_10s": (
                lambda b=batch: vae.encode(b, SAMPLE_RATE),
                True,
            ),
            "unpadded_serial_unchunked": (
                lambda cs=clips: [
                    vae.encode(w, SAMPLE_RATE, chunk_samples=max(vae.encoder_chunk_size, int(w.shape[-1])))
                    for w in cs
                ],
                False,
            ),
            "unpadded_serial_chunked_10s": (
                lambda cs=clips: [vae.encode(w, SAMPLE_RATE) for w in cs],
                False,
            ),
        }

        strat_out: dict[str, object] = {}
        for sname, (fn, is_padded_batch) in strategies.items():
            stats = measure_strategy(fn, baseline_alloc_mib)
            eff_audio_s_per_s = real_audio_s / (stats["median_ms"] / 1000.0)
            stats["real_audio_s"] = round(real_audio_s, 3)
            stats["padded_audio_s"] = round(padded_audio_s, 3) if is_padded_batch else round(real_audio_s, 3)
            stats["padding_waste_pct"] = round(padding_waste_pct, 1) if is_padded_batch else 0.0
            stats["effective_audio_s_per_s"] = round(eff_audio_s_per_s, 1)
            stats["short_clip_first_wait_ms"] = (
                stats["median_ms"] if is_padded_batch else single_short["median_ms"]
            )
            strat_out[sname] = stats
            print(f"[{name}] {sname}: {json.dumps(stats)}")

        results["compositions"][name] = {  # type: ignore[index]
            "clip_durs_s": durs,
            "real_audio_s": round(real_audio_s, 3),
            "padded_audio_s": round(padded_audio_s, 3),
            "padding_waste_pct": round(padding_waste_pct, 1),
            "strategies": strat_out,
        }

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
