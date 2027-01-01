"""table.py <test> <output dir>: every run of every version next to each other. Stops when a result is missing."""
import glob, hashlib, json, statistics, sys
from pathlib import Path

TEST, ROOT = sys.argv[1], Path(sys.argv[2])
runs = {}
for path in sorted(ROOT.glob("[0-9]*_*"), key=lambda path: int(path.name.split("_")[0])):
    runs.setdefault(path.name.split("_", 1)[1], []).append(path)
ROUNDS = {"seedtts": 3, "seedtts16": 3, "dual": 3, "loads": 2, "voxcpm15": 1}[TEST]
assert all(len(paths) == ROUNDS for paths in runs.values()), f"every version needs {ROUNDS} servers: {runs}"
metas = {path: json.loads((path / "meta.json").read_text()) for paths in runs.values() for path in paths}
in_order = sorted(metas, key=lambda path: int(path.name.split("_")[0]))
assert in_order == sorted(metas, key=lambda path: metas[path]["started"]), "the servers did not run in order"
for side, paths in runs.items():
    (commit,), (gpu,) = {metas[path]["commit"] for path in paths}, {metas[path]["gpu"] for path in metas}
    print(f"{side}: {commit}, {gpu}")

def result(run, load, file):
    (path,) = run.glob(f"{load}/c*/{file}.json")
    return json.loads(path.read_text())

def summary(run, load, file):
    found = result(run, load, file)["summary"]
    assert not found.get("skipped"), f"{run} {load} {file}: {found['skipped']} requests were not scored"
    return found

def split(load, is_long, pick):
    """The short and the long clips of a mixed load, each on its own."""
    def value(run):
        requests = [r for r in result(run, load, "speed_results")["per_request"] if r["id"].endswith("_long") == is_long]
        assert len(requests) == (15 if is_long else 45), f"{run} {load}: {len(requests)} requests"
        return pick([r for r in requests if r["is_success"]]) * 1000
    return value

def percentile(values, percent):
    return statistics.quantiles(values, n=100, method="inclusive")[percent - 1]

def row(label, unit, value):
    cells = {side: [value(run) for run in paths] for side, paths in runs.items()}
    print(f"{label:42}", *(f"{side}: {statistics.mean(v):9.2f} ({', '.join(f'{x:.2f}' for x in v)})  " for side, v in cells.items()), unit)

def speed(load, field, scale=1):
    def value(run):
        found = summary(run, load, "speed_results")[field]
        return float("nan") if found is None else found * scale  # nan: the client could not measure it
    return value

def burst(pick):
    def value(run):
        requests = [r for k in range(3) for r in json.loads((run / f"burst{k}.json").read_text()) if r["name"].startswith("text")]
        return pick(requests)
    return value

PROFILED = {"stop3": 24, "stop15": 24, "stop30": 24, "mixed": 60}  # clips of 3-9, 15 and 30 s, and the mix

def engine_stop(load, pick):
    def value(run):
        started, stops = {}, []
        events = [json.loads(entry) for path in glob.glob(f"{run}/events_{load}/**/*.jsonl", recursive=True) for entry in open(path)]
        for event in sorted(events, key=lambda event: event["timestamp_ns"]):
            if event["event_name"] == "scheduler_request_build_start":
                started[event["request_id"]] = event["timestamp_ns"]
            elif event["event_name"] == "scheduler_request_build_end":
                stops.append((event["timestamp_ns"] - started.pop(event["request_id"])) / 1e6)
        assert len(stops) == PROFILED[load], f"{run} {load}: {len(stops)} requests in the profile"
        return pick(stops)
    return value

def between(load, start, end, pick):
    """Milliseconds between two (stage, event) pairs of each request."""
    def value(run):
        times = {}
        for path in glob.glob(f"{run}/events_{load}/**/*.jsonl", recursive=True):
            for event in map(json.loads, open(path)):
                if (event["stage"], event["event_name"]) in (start, end):
                    times.setdefault(event["request_id"], {})[event["stage"], event["event_name"]] = event["timestamp_ns"]
        assert len(times) == PROFILED[load] and all(len(pair) == 2 for pair in times.values()), f"{run} {load}: requests are missing in the profile"
        return pick([(pair[end] - pair[start]) / 1e6 for pair in times.values()])
    return value

meta = lambda field: lambda run: json.loads((run / "meta.json").read_text())[field]
row("startup", "s", meta("startup_s"))
row("idle GPU memory", "MiB", meta("idle_mib"))
LOADS = {
    "seedtts": ("whole16", "seed1", "seed8", "seed16", "bare8"),
    "seedtts16": ("seed16",),
    "dual": ("stream8", "en8"),
    "voxcpm15": (),  # only its audio is compared
    "loads": ("one_text", "one_clip", "text16", "short16", "cached16", "one_30s", "mixed8", "mixed16", "only30", "long"),
}
NOT_STREAMED = ("whole16", "en8")
for load in LOADS[TEST]:
    print()
    if TEST == "seedtts" and load in ("seed16", "whole16"):
        print("16 requests on 8 slots: half of them wait, so first audio and latency here are mostly waiting time")
    requests = {summary(run, load, "speed_results")["total_requests"] for paths in runs.values() for run in paths}
    print(f"{load}: {requests} requests per server")
    for field, unit, scale in (("audio_ttfp_median_s", "ms", 1000), ("audio_ttfp_p95_s", "ms", 1000), ("inter_chunk_p99_s", "ms", 1000), ("latency_mean_s", "ms", 1000), ("latency_p95_s", "ms", 1000), ("latency_p99_s", "ms", 1000),
                               ("rtf_mean", "", 1), ("rtf_p95", "", 1), ("throughput_qps", "requests/s", 1), ("audio_throughput_s_per_s", "s/s", 1), ("gpu_memory_peak_mib", "MiB", 1),
                               ("audio_duration_mean_s", "s", 1), ("max_token_hits", "requests", 1), ("finish_reason_observed", "requests", 1), ("failed_requests", "requests", 1)):
        is_time = unit == "ms"
        if load in NOT_STREAMED and field in ("audio_ttfp_median_s", "audio_ttfp_p95_s", "inter_chunk_p99_s"):
            continue  # not streamed
        elif load.startswith("mixed") and is_time:
            continue  # short and long clips get their own rows below
        elif load == "long" and field not in ("audio_duration_mean_s", "max_token_hits", "finish_reason_observed", "failed_requests"):
            continue  # a quality load: two of three requests find their clip in the cache
        else:
            name = "GPU memory peak so far on this server" if field == "gpu_memory_peak_mib" else field
            row(f"{load} {name}", unit, speed(load, field, scale))
    for name, is_long in (("short clips", False), ("long clips", True)) if load.startswith("mixed") else ():
        row(f"{load} {name}: first audio median", "ms", split(load, is_long, lambda rs: statistics.median(r["audio_ttfp_s"] for r in rs)))
        row(f"{load} {name}: first audio p95", "ms", split(load, is_long, lambda rs: percentile([r["audio_ttfp_s"] for r in rs], 95)))
        row(f"{load} {name}: chunk gap p99", "ms", split(load, is_long, lambda rs: percentile([gap for r in rs for gap in r["inter_chunk_s"] or []], 99)))
        row(f"{load} {name}: latency p95", "ms", split(load, is_long, lambda rs: percentile([r["latency_s"] for r in rs], 95)))
print()
WER = {"seedtts": ("seed8", "seed16", "whole16", "bare8"), "seedtts16": ("seed16",), "dual": ("stream8", "en8"), "voxcpm15": (), "loads": ("long",)}
VOICE = {"seedtts": ("whole16", "bare8"), "seedtts16": (), "dual": ("en8",), "voxcpm15": (), "loads": ("long",)}
for load in WER[TEST]:
    row(f"{load} WER", "%", lambda run: summary(run, load, "wer_results")["wer_corpus"] * 100)
for load in VOICE[TEST]:
    row(f"{load} UTMOS", "", lambda run: summary(run, load, "utmos_results")["utmos_mean"])
    row(f"{load} speaker similarity", "", lambda run: summary(run, load, "similarity_results")["speaker_similarity_mean"])
if TEST == "loads":
    print()
    for load in ("stop3", "stop15", "stop30"):
        row(f"engine stop {load} median", "ms", engine_stop(load, statistics.median))
        row(f"engine stop {load} longest single one", "ms", engine_stop(load, max))
    print()
    arrival, build_end = ("preprocessing", "stage_input_received"), ("tts_engine", "scheduler_request_build_end")
    in_engine, build_start = ("tts_engine", "stage_input_received"), ("tts_engine", "scheduler_request_build_start")
    for load in PROFILED:  # 8 at once. "Clip ready" covers reading, waiting and encoding, wherever a version does them
        for label, start, end in ("arrival until clip ready", arrival, build_end), ("wait for the engine thread", in_engine, build_start):
            row(f"{load} {label}, median", "ms", between(load, start, end, statistics.median))
            row(f"{load} {label}, p95", "ms", between(load, start, end, lambda waits: percentile(waits, 95)))
    print()
    row("burst, text only: first audio median", "ms", burst(lambda rs: statistics.median(r["chunk_times_ms"][0] for r in rs)))
    row("burst, text only: second chunk median", "ms", burst(lambda rs: statistics.median(r["chunk_times_ms"][1] for r in rs)))
    row("burst, text only: p99 chunk gap after the second chunk", "ms", burst(lambda rs: percentile([b - a for r in rs for a, b in zip(r["chunk_times_ms"][1:], r["chunk_times_ms"][2:])], 99)))
    row("burst, text only: requests with a playback stop", "of 24", burst(lambda rs: sum(r["longest_stop_ms"] > 0 for r in rs)))
    row("burst, text only: longest playback stop", "ms", burst(lambda rs: max(r["longest_stop_ms"] for r in rs)))
    print()
if TEST in ("loads", "voxcpm15"):
    sides = list(runs)
    for load in ("one_text", "one_clip"):  # how much main differs from itself, same seed
        other = ROOT / f"warm_{sides[0]}"
        wavs = list(runs[sides[0]][0].glob(f"{load}/**/*.wav"))
        same = sum(wav.read_bytes() == (other / wav.relative_to(runs[sides[0]][0])).read_bytes() for wav in wavs)
        print(f"{load}: {same} of {len(wavs)} WAVs of {sides[0]} are bit-identical to those of another {sides[0]} server")
    for load in ("one_text", "one_clip"):
        for side in sides[1:]:
            same = total = 0
            for a, b in zip(runs[sides[0]], runs[side]):
                for wav in a.glob(f"{load}/**/*.wav"):
                    total += 1
                    same += hashlib.sha256(wav.read_bytes()).digest() == hashlib.sha256((b / wav.relative_to(a)).read_bytes()).digest()
            assert total == 30 * ROUNDS, f"{load} {side}: {total} WAVs"
            print(f"{load}: {same} of {total} WAVs of {side} are bit-identical to {sides[0]}")
