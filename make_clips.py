"""make_clips.py <SeedTTS EN parquet>: builds the voice clips and request lists. Every clip in a list is a different recording, except in "long" (48 clips, three texts each) and "cached" (the 48 clips of "fill", four texts each)."""
import io, os, sys
from pathlib import Path

import librosa, numpy as np, pyarrow.parquet as pq, soundfile as sf

OUT = Path(os.environ.get("W", "/work")) / "data"
(OUT / "clips").mkdir(parents=True, exist_ok=True)
rows = pq.read_table(sys.argv[1]).to_pylist()
texts = [" ".join(row["target_text"].replace("|", " ").split()) for row in rows]
voices = list({row["ref_audio"]["bytes"]: row for row in rows}.values())  # 666 recordings in 1,088 rows

def line(name, voice, seconds, text):
    row = voices[voice]
    wav, rate = sf.read(io.BytesIO(row["ref_audio"]["bytes"]), dtype="float32", always_2d=True)
    samples = librosa.resample(wav.mean(axis=1), orig_sr=rate, target_sr=16000)
    if seconds:
        samples = np.resize(samples, int(seconds * 16000))  # one person's recording, repeated
    path = f"clips/{voice}_{f'long_{int(seconds)}s' if seconds else 'short'}.wav"
    sf.write(OUT / path, samples, 16000, subtype="PCM_16")
    return f"{name}|{' '.join(row['ref_text'].replace('|', ' ').split())}|{path}|{texts[text]}"

def lines(name, first_voice, count, seconds=(None,)):
    return [line(f"{name}{i}{'_long' if seconds[i % len(seconds)] else ''}", first_voice + i, seconds[i % len(seconds)], first_voice + i)
            for i in range(count)]

LONG = (15, 20, 30.08)
lists = {
    "evict": lines("evict", 0, 64),
    "core": lines("core", 64, 30),
    "short": lines("short", 94, 192),
    "mixed": lines("mixed", 286, 60, (None, None, None, 15, None, None, None, 20, None, None, None, 30.08)),
    "long": [line(f"long{i}", 346 + i % 48, LONG[i % 48 // 16], 346 + i) for i in range(144)],
    "fill": lines("fill", 554, 48),
    "cached": [line(f"cached{i}", 554 + i % 48, None, 602 + i) for i in range(192)],
    "only30": lines("only30", 394, 32, (30.08,)),
    "alone30": lines("alone30", 426, 8, (30.08,)),
    "stop3": lines("stop3", 434, 24),
    "stop15": lines("stop15", 458, 24, (15,)),
    "stop30": lines("stop30", 482, 24, (30.08,)),
    **{f"burst{k}": [entry for pair in zip(lines("voice", 506 + 16 * k, 8, (30.08,)), lines("text", 514 + 16 * k, 8)) for entry in pair] for k in range(3)},
}
for name, entries in lists.items():
    (OUT / f"{name}.lst").write_text("\n".join(entries) + "\n")
