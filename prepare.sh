#!/bin/bash
# prepare.sh <base commit> <name>=<commit> ...: inside the container of docs/developer_reference/tts_bench.md, with /work mounted.
# Checks out main and every named commit next to it, and "both" when there are two. Then installs what the image lacks,
# downloads the models and SeedTTS, and builds the clips.
set -euo pipefail
SUITE=$(cd "$(dirname "$0")" && pwd); W=${W:-/work}; PY=${PY:-/opt/sglang/bin/python}; FORK=${FORK:-https://github.com/Khochawongwat/sglang-omni}
BASE=$1; shift; cd $W
[ -d main ] || git clone -q ${UPSTREAM:-https://github.com/sgl-project/sglang-omni} main
git -C main checkout -q --detach $BASE
for version in "$@"; do
  git -C main fetch -q $FORK ${version#*=}; [ -d ${version%%=*} ] || git -C main worktree add -q --detach ../${version%%=*} ${version#*=}; done
if [ $# = 2 ] && [ ! -d both ]; then
  git -C main worktree add -q --detach ../both ${1#*=}; git -C both -c user.name=bench -c user.email=bench@localhost merge -q --no-edit ${2#*=}; fi
for version in main "${@%%=*}"; do echo "$version $(git -C $version rev-parse HEAD)"; done
cd main; export PYTHONPATH=$PWD
# the image's own builds must stay: note them once, before the first install, and compare after every install
versions() { $PY -c "from importlib.metadata import version; print(*(f'{name} {version(name)}' for name in ('torch', 'sglang', 'flashinfer-python')))"; }
[ -s $W/image.txt ] || versions > $W/image.txt
# as docs/developer_reference/tts_bench.md installs them; sed drops the empty line printed when nothing is missing
$PY .github/scripts/omni_missing_dependencies.py pyproject.toml | sed '/^$/d' | tee $W/missing.txt | xargs -r -d '\n' -n 1 $PY -m pip install
$PY .github/scripts/omni_missing_dependencies.py --overrides pyproject.toml | sed '/^$/d' | tee -a $W/missing.txt | xargs -r -d '\n' $PY -m pip install --no-deps
installed=$(versions); [ "$installed" = "$(cat $W/image.txt)" ] || { echo "STOP: the install changed the image from $(cat $W/image.txt) to $installed"; exit 1; }
hf download openbmb/VoxCPM2 --revision 7936080b41163874f38610f46f438e2c0757f9fd
hf download openbmb/VoxCPM1.5 --revision cdaae72f8ca2d51971c93f0a02430c4209016f6b
hf download Qwen/Qwen3-ASR-1.7B --revision 7278e1e70fe206f11671096ffdd38061171dd6e5
hf download wilsonzheng0327/Qwen3-ASR-1.7B-dflash --revision d62bd4051e68282e02f93de774036a35f22f1373
HUB=/root/.cache/huggingface/hub; mkdir -p $HUB/models--Qwen--Qwen3-ASR-1.7B/refs; printf 7278e1e70fe206f11671096ffdd38061171dd6e5 > $HUB/models--Qwen--Qwen3-ASR-1.7B/refs/main
SEEDTTS=$(hf download zhaochenyang20/seed-tts-eval-arrow --repo-type dataset --revision 27f4c1adee83b5b29b7c4b375f6b976324bda308 | tail -1)
$PY "$SUITE/make_clips.py" "$SEEDTTS/data/en-00000-of-00001.parquet"
$PY -m benchmarks.metrics.speaker_similarity_assets --warm-cache
$PY -c "from benchmarks.metrics.utmos import ensure_utmos_assets; print(ensure_utmos_assets())"
echo PREPARED
