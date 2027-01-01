#!/bin/bash
# abba.sh <test> <name>=<checkout> <name>=<checkout> ...: a thrown-away server per version, then every version once per round,
# in order, in reverse, in order (A B C D, D C B A, A B C D), then scores and the table. Tests:
# seedtts: SeedTTS EN on default settings. seedtts16: with 16 slots. dual: ref_continuation.
# voxcpm15: is the audio of VoxCPM 1.5 still the same. loads: what SeedTTS lacks: long, mixed and cached clips, text only, bursts.
# It stops at the first failure. The same command then goes on from that server, so the order stays. OUT=<new folder> adds another set of runs.
set -euo pipefail
export SUITE=$(cd "$(dirname "$0")" && pwd) W=${W:-/work} PY=${PY:-/opt/sglang/bin/python}
export CUDA_VISIBLE_DEVICES=0 SGLANG_OMNI_STRICT_PORT=1 TMPDIR=$W/tmp
export SEEDTTS=${SEEDTTS:-/root/.cache/huggingface/hub/datasets--zhaochenyang20--seed-tts-eval-arrow/snapshots/27f4c1adee83b5b29b7c4b375f6b976324bda308}
TEST=$1; shift
case $TEST in
  seedtts)   CONFIG=slots_default.yaml ROUNDS=3 WER="seed8 seed16 whole16 bare8" VOICE="whole16 bare8";;
  seedtts16) CONFIG=slots_16.yaml      ROUNDS=3 WER="seed16"                     VOICE="";;
  dual)      CONFIG=slots_default.yaml ROUNDS=3 WER="stream8 en8"                VOICE="en8";;
  voxcpm15)  CONFIG=voxcpm15.yaml      ROUNDS=1 WER=""                           VOICE="";;
  loads)     CONFIG=slots_16.yaml      ROUNDS=2 WER="long"                       VOICE="long";;
  *) exit 2;;
esac
export CONFIG MODEL=$(sed -n 's/^model_path: //p' $SUITE/$CONFIG)
OUT=${OUT:-$W/out_$TEST}; ASR=Qwen/Qwen3-ASR-1.7B; MAIN=$(cd "${1#*=}" && pwd); mkdir -p "$OUT" $TMPDIR
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
server() { # output name, checkout, seed, mode
  [ -f "$OUT/$1/done" ] && return; rm -rf "${OUT:?}/$1"; say "start $1"
  HF_HUB_OFFLINE=1 bash "$SUITE/one_server.sh" "$2" "$OUT/$1" $3 $TEST $4 || { say "FAILED $1"; exit 1; }; }
$PY -c "import os, platform, sglang, torch; print('python', platform.python_version(), 'sglang', sglang.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'cpus', sorted(getattr(os, 'sched_getaffinity', lambda _: [])(0)))" > "$OUT/software.txt"
{ lscpu | grep 'Model name'; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } >> "$OUT/software.txt" || true
server "warm_${1%%=*}" "${1#*=}" 1234 first
for side in "${@:2}"; do [ $TEST = voxcpm15 ] || server "warm_${side%%=*}" "${side#*=}" 1234 warm; done
n=0
for round in $(seq $ROUNDS); do
  for i in $(if [ $((round % 2)) = 1 ]; then seq 1 $#; else seq $# -1 1; fi); do
    n=$((n + 1)); server "${n}_${!i%%=*}" "${!i#*=}" $((1233 + round)) measure; done; done
say "generated, now scoring"
cd "$MAIN"; export PYTHONPATH=$MAIN
score() { # run, load, metrics, extra flags
  $PY -m benchmarks score "$1/$2"/c* --benchmark tts/seedtts-en --metrics $3 "${@:4}" > "$1/${3%%,*}_$2.log" 2>&1 || { say "FAILED $3 $1/$2"; tail -5 "$1/${3%%,*}_$2.log"; exit 1; }; }
if [ -n "$WER" ]; then  # one ASR server for all runs, as "benchmarks ab" does
  HF_HUB_OFFLINE=1 setsid $PY -m sglang_omni.cli serve --model-path $ASR --host 127.0.0.1 --port ${ASR_PORT:-8001} > "$OUT/asr.log" 2>&1 &
  SERVER=$!; trap 'kill -TERM -$SERVER 2>/dev/null || true' EXIT
  until curl -sf http://127.0.0.1:${ASR_PORT:-8001}/health > /dev/null; do kill -0 $SERVER; sleep 0.5; done
  for run in "$OUT"/[0-9]*_*; do for load in $WER; do score "$run" $load wer --asr-base-url http://127.0.0.1:${ASR_PORT:-8001} --asr-model $ASR; done; done
  kill -TERM -$SERVER; wait $SERVER 2>/dev/null || true; trap - EXIT
fi
for run in "$OUT"/[0-9]*_*; do for load in $VOICE; do score "$run" $load utmos,similarity; done; done
say "scored"
$PY "$SUITE/table.py" $TEST "$OUT" | tee "$OUT/table.txt"
