#!/bin/bash
# one_server.sh <checkout> <output dir> <seed> <seedtts|seedtts16|dual|voxcpm15|loads> <warm|first|measure>: one fresh server and every load of that test once.
# warm and first are thrown away: warm runs only short clips, first runs every load, so nothing compiles for the first time in a counted run.
# Any failed load or request stops it, and then there is no "done" file.
set -euo pipefail
CODE=$(cd "$1" && pwd); OUT=$2; SEED=$3; D=$W/data; export URL=http://127.0.0.1:${PORT:-8000}
mkdir -p "$OUT"; cd "$CODE"; export PYTHONPATH=$CODE
gpu_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }
for _ in $(seq 60); do [ "$(gpu_mib)" -lt 1000 ] && break; sleep 1; done; [ "$(gpu_mib)" -lt 1000 ]
if curl -s -m 2 $URL/health > /dev/null; then echo "another server already answers on $URL"; exit 1; fi
began=$(date +%s.%N)
setsid $PY -m sglang_omni.cli serve --config $SUITE/$CONFIG --host 127.0.0.1 --port ${PORT:-8000} --allowed-local-media-path $W > "$OUT/server.log" 2>&1 &
SERVER=$!; trap 'kill -TERM -$SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT
until curl -sf $URL/health > /dev/null; do kill -0 $SERVER || { tail -20 "$OUT/server.log"; exit 1; }; sleep 0.1; done
ready=$(date +%s.%N)
$PY -c "import json, sglang_omni; print(json.dumps({'started': $began, 'startup_s': round($ready - $began, 1), 'gpu': '$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)', 'idle_mib': $(gpu_mib), 'code': sglang_omni.__file__, 'commit': '$(git rev-parse HEAD)'}))" > "$OUT/meta.json"
load() { # name, list, requests at once, extra flags
  local list=$D/$2.lst own="--seed $SEED"
  if [ $2 = seedtts ]; then list=$SEEDTTS own=""; fi  # tts_bench.md sets no seed
  $PY -m benchmarks run tts/seedtts-en --base-url $URL --model "$MODEL" --dataset-source $list --output-dir "$OUT/$1" \
    --concurrency $3 $own ${STREAM---stream} --monitor "${@:4}" > "$OUT/$1.log" 2>&1 \
    || { echo "FAILED $OUT/$1"; tail -5 "$OUT/$1.log"; exit 1; }; }
dual() { # name, list, extra flags: ref_continuation, 8 at once
  $PY "$SUITE/run_dual_bench.py" --base-url $URL --model "$MODEL" --dataset-source $2 --output-dir "$OUT/$1/c8" --save-audio-dir "$OUT/$1/c8/audio" \
    --concurrency 8 --warmup 8 --seed $SEED --reference-mode ref_continuation --monitor "${@:3}" > "$OUT/$1.log" 2>&1 \
    || { echo "FAILED $OUT/$1"; tail -5 "$OUT/$1.log"; exit 1; }; }
evict() { load evict evict 8; rm -rf "$OUT/evict"; }  # 64 other clips push everything out of the 64-entry cache
profile() { # start or stop, name, extra fields; the default buffer of 1024 events per thread is too small for streamed requests
  curl -sf -X POST $URL/$1_request_profile -H "Content-Type: application/json" -d "{\"run_id\":\"$2\"$3}" > /dev/null; }
profile_written() { # folder, requests
  $PY - "$1" $2 <<'P'
import asyncio, glob, json, sys
from benchmarks.benchmarker.asr_profiling import wait_for_profile_flush
assert asyncio.run(wait_for_profile_flush(sys.argv[1])), "the profile was not written"
states = [json.load(open(path)) for path in glob.glob(sys.argv[1] + "/run_status_*.json")]
assert states and all(state["complete"] for state in states), states
built = sum("scheduler_request_build_end" in event for path in glob.glob(sys.argv[1] + "/events_*.jsonl") for event in open(path))
assert built == int(sys.argv[2]), f"{built} of {sys.argv[2]} requests are in the profile"
P
}
if [ $4 = loads ]; then load warm evict 16; fi
if [ $4 = loads ] && [ $5 != measure ]; then  # cancelled requests, broken clips, and the same audio before and after
  $PY "$SUITE/live_check.py" --base-url $URL --model "$MODEL" --core-lst $D/core.lst --mixed-lst $D/long.lst --data-root $D --out "$OUT/live_check.json" > "$OUT/live_check.log" 2>&1 \
    || { echo "FAILED $OUT/live_check"; tail -5 "$OUT/live_check.log"; exit 1; }
  evict
fi
if [ $5 = warm ]; then load short short 16; touch "$OUT/done"; exit; fi
case $4 in
  seedtts)  # first the run of tts_bench.md: not streamed, 16 at once. Then streamed at 1, 8 and 16, and without transcript
    STREAM="" load whole16 seedtts 16; load seed1 seedtts 1 --max-samples 256; load seed8 seedtts 8; load seed16 seedtts 16; load bare8 seedtts 8 --no-ref-text;;
  seedtts16) load seed16 seedtts 16;;
  dual) dual stream8 $SEEDTTS --stream; dual en8 $SEEDTTS;;  # en8 is how issue 4006 scored VoxCPM2 in English
  voxcpm15) load one_text core 1 --no-ref-audio; load one_clip core 1;;
esac
if [ $4 != loads ]; then touch "$OUT/done"; exit; fi
load one_text core 1 --no-ref-audio
load one_clip core 1
load text16 short 16 --no-ref-audio
load short16 short 16
load fill fill 8; load cached16 cached 16  # 48 clips the server already has, four texts each
load one_30s alone30 1 --no-ref-text  # the first long clip: peak memory only ever grows on a server
evict; load mixed8 mixed 8 --no-ref-text
evict; load mixed16 mixed 16 --no-ref-text
evict; load only30 only30 16 --no-ref-text
evict; for k in 0 1 2; do $PY "$SUITE/burst.py" $D/burst$k.lst > "$OUT/burst$k.json"; done
evict; for clip in stop3 stop15 stop30 mixed; do
  profile start $clip ",\"event_dir\":\"$OUT/events_$clip\",\"event_buffer_capacity\":65536"; load profile_$clip $clip 8 --no-ref-text --warmup 0; profile stop $clip ""; profile_written "$OUT/events_$clip" $(wc -l < $D/$clip.lst); done
evict; load long long 8 --no-ref-text
for name in warm text16 short16 fill cached16 mixed8 mixed16 only30 profile_{stop3,stop15,stop30,mixed}; do find "$OUT/$name" -name '*.wav' -delete; done
touch "$OUT/done"
