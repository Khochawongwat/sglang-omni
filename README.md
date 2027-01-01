# VoxCPM2 reference encoding: benchmark scripts

They measured the two pull requests for M1-2 of sgl-project/sglang-omni#4006. Measured on one RTX PRO 6000.

1. Start the container from "Start the container" in `docs/developer_reference/tts_bench.md`, clone this branch into `/work/bench`, and run everything inside the container from there.
2. Prepare the code, models and clips: `bash prepare.sh <base commit> pr6=<commit> pr5=<commit>`. One pull request alone works too. With two, `both` is their merge.
3. Run a test. Each starts one thrown-away server per version, then every version once per round, in order and in reverse, and prints a table.

```bash
V="main=/work/main pr6=/work/pr6 both=/work/both pr5=/work/pr5"   # or main and one version
bash abba.sh seedtts main=/work/main both=/work/both    # SeedTTS EN, default settings, three rounds
bash abba.sh dual main=/work/main both=/work/both       # the same in ref_continuation mode
bash abba.sh seedtts16 main=/work/main both=/work/both  # the same with 16 slots
bash abba.sh loads $V                                   # long, mixed, new and cached clips, text only, bursts, two rounds
bash abba.sh voxcpm15 $V                                # is the audio of VoxCPM 1.5 bit-identical
bash gpu_checks.sh /work/pr6 /work/pr5 /work/both       # unit tests, encoder alone, padding
```

The servers run `benchmarks run` and `benchmarks score` from the repository. `run_dual_bench.py` uses the same client functions, because `benchmarks run` cannot send `ref_continuation`.

These are the scripts that produced the numbers, cleaned up afterwards. Since then they only ran without a GPU, against a stand-in server.
