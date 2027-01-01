import json, os, statistics, sys
from pathlib import Path

import soundfile as sf, torch
from sglang_omni.models.voxcpm_common.audio_vae import AudioVAEV2
from sglang_omni.models.voxcpm_common.weights import load_audiovae_checkpoint

model = sys.argv[1]
vae = AudioVAEV2(config=json.load(open(f"{model}/config.json"))["audio_vae_config"])
load_audiovae_checkpoint(vae, model, map_location="cpu", strict=True)
vae = vae.to(device="cuda", dtype=torch.float32).eval()
vae.optimize_for_inference(cast_decoder_bf16=True)
data = Path(os.environ.get("W", "/work")) / "data"

speech = torch.from_numpy(sf.read(data / "clips/426_long_30s.wav", dtype="float32")[0]).cuda()[None]

def whole(clip):  # one pass, as main encodes
    return vae.encoder(vae.preprocess(clip[:, None], 16000))["mu"]

def chunked(clip):
    return vae.encode(clip, 16000)

def measure(encode):
    for _ in range(10):
        encode()
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    weights = torch.cuda.memory_allocated()
    times = []
    for _ in range(30):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record(); encode(); end.record(); torch.cuda.synchronize()
        times.append(begin.elapsed_time(end))
    return f"{statistics.median(times):5.1f} ms {(torch.cuda.max_memory_allocated() - weights) / 2**20:6.0f} MiB on top of {weights / 2**20:.0f} MiB held before"

with torch.inference_mode():
    for samples in (176000, 240000, 320000, 481280):
        clip = speech[:, :samples]
        print(f"{samples / 16000:5.2f} s | single pass", measure(lambda: whole(clip)), "| chunked", measure(lambda: chunked(clip)))
    for tf32 in (True, False):  # serving leaves it on
        torch.backends.cudnn.allow_tf32 = tf32
        for samples in (240000, 320000, 481280):
            clip = speech[:, :samples]
            print(f"{samples / 16000:5.2f} s | largest difference chunked against single pass, TF32 {'on' if tf32 else 'off'}: {(whole(clip) - chunked(clip)).abs().max():.2g} (largest value {whole(clip).abs().max():.2g})")
