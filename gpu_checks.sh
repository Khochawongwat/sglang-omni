#!/bin/bash
# gpu_checks.sh <checkout> ...: the unit tests with a GPU for each, then the encoder alone and the cost of padding for one with part 1.
set -uo pipefail
SUITE=$(cd "$(dirname "$0")" && pwd); W=${W:-/work}; PY=${PY:-/opt/sglang/bin/python}; OUT=${OUT:-$W/out_checks}
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1; mkdir -p "$OUT"; failed=0
for code in "$@"; do
  name=$(basename "$code"); tests="tests/unit_test/voxcpm tests/unit_test/scheduling/test_reference_encoder.py"
  (cd "$code" && PYTHONPATH=$PWD $PY -W ignore -m pytest -q -rs -p no:cacheprovider $tests) > "$OUT/tests_$name.log" 2>&1 || failed=1
  echo "$name: $(tail -1 "$OUT/tests_$name.log")"; grep SKIPPED "$OUT/tests_$name.log"
done
part1=$(grep -l DEFAULT_ENCODER_CHUNK_SAMPLES "${@/%//sglang_omni/models/voxcpm_common/audio_vae.py}" | head -1)
[ -n "$part1" ] || { echo "no checkout has part 1, so the encoder is not measured"; exit $failed; }
cd "${part1%/sglang_omni/*}"; export PYTHONPATH=$PWD
$PY "$SUITE/encode_bench.py" "$(sed -n 's/^model_path: //p' "$SUITE/slots_16.yaml")" 2>&1 | tee "$OUT/encoder.txt" || failed=1
$PY "$SUITE/bench_padding_overhead.py" > "$OUT/padding.log" 2>&1 || failed=1
exit $failed
