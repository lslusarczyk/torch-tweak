---
name: performance-report
description: >-
  Run Torch Tweak performance benchmarks and update PERFORMANCE.md, its figures,
  tables, and per-case notes from the measured JSON results. Use when running or
  editing benchmark cases or adding commentary about a case run.
---
<!--
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->

# Torch Tweak performance report

The report is `PERFORMANCE.md`; its figures and generated sections come from the
JSON results in `benchmarks/performance/results/<version>/`.

## Report content and evidence

- Report measured values only. Do not infer, fabricate, or round a value to make
  a result look better.
- State the tested revision, dependency versions, GPU and host environment,
  input shapes, and environment variables that change backend selection.
- State the warmup policy, run count, synchronization, and cache state.
- Separate measurement from interpretation. Use cautious language for causal
  explanations and support them with evidence or a repeat measurement.
- Report neutral, slower, and failed runs plainly, not only improvements.
- Keep the report self-contained and its reproduction commands complete enough
  to rerun the experiment.
- Write concise technical English. Avoid marketing language, unexplained
  adjectives, and secrets or unnecessary personal paths.
- Do not hide an anomalous number; explain it in that case run's notes.

## Benchmark runs

- Run each case in its own process with an empty Torch Tweak cache.
- On Battlemage GPUs, run with `EnableLEO=1` so OpenVINO can use OpenCL on
  Level Zero. Keep one GPU visible with `ZE_AFFINITY_MASK=0`.
- Use the packages pinned in
  `benchmarks/performance/results/<version>/constraints.txt`.
- From `benchmarks/performance`:

```bash
EnableLEO=1 ZE_AFFINITY_MASK=0 ../../venv/bin/python run.py --output results/mine
EnableLEO=1 ZE_AFFINITY_MASK=0 ../../venv/bin/python run.py --output results/mine --case resnet50-b32
```

- Each case writes one JSON file with the environment, depth latencies, and the
  result of every backend on every tuned module.
- Warmup is 5 calls and latency is the median of 10 calls. The eager baseline
  is the lower of one measurement before and one after tuning. A short case can
  still be affected by GPU clocks ramping during the first measured cut.
- The cases are defined in `benchmarks/performance/cases.py`.

## Generated report

- Do not edit text between `<!-- BEGIN name -->` and `<!-- END name -->`, or SVG
  files under `benchmarks/performance/results/<version>/figures/`, by hand.
- Edit high-level prose outside the markers directly when the summary, method,
  or limitations change. Keep it consistent with the generated tables.
- Regenerate from `benchmarks/performance` with an environment that has `torch`
  and `matplotlib`:

```bash
python report.py --results results/0.6.0 --report ../../PERFORMANCE.md
```

- Run the generator twice and check `git status`; it is expected to be
  idempotent.
- If you change `report.py`, run `ruff check` and `ruff format --check` on it.

## Per-run notes

Use `benchmarks/performance/results/<version>/notes.json` for commentary about a
case run. It is a hand-maintained JSON file next to the GPU result directories;
`run.py` does not overwrite it, and `report.py` loads it automatically.

Schema: case name -> GPU label -> Markdown string or list of paragraphs.
Use the GPU labels shown in the report (`Arc Pro B70`, `Arc B580`), not the
results directory names.

```json
{
  "esm2-150m-s1024": {
    "Arc Pro B70": [
      "First paragraph in Markdown.",
      "Second paragraph in Markdown."
    ]
  }
}
```

`report.py` inserts the text as a `**Notes**` section after the eager/tuned
latency line in that case run's details, before the depth table. Notes also
appear for failed cases.

Add a note when:

- a measurement is unusual (clock ramp, cold start, cache state, warmup effect,
  compile scope, wrapper overhead, repeat-run disagreement);
- a backend fails, returns a wrong output, or is rejected;
- a cut gain comes from backend mixing or from a compiler/Transformers
  interaction;
- the user asks for a comment or explanation on a case.

Keep notes factual and tied to evidence: give the mechanism, the affected
numbers, and any repeat measurement. If a note changes the high-level
interpretation, also update the prose outside the generated markers.
