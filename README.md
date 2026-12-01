# COMP 480/580 Assignment 2: MinHash for Efficient Agent Trajectories

Yuri Ishitoya (yi10). The three required files:

| File | What it does |
|---|---|
| `minhash.py` | Word 3-shingles, 128 universal hash functions over blake2b, Jaccard estimate, banded LSH index. |
| `policy.py` | Task-level reuse: LSH retrieval, then the dataset's identity-field gate, then a similarity threshold. |
| `content.py` | Content-level reuse: near-duplicate tool outputs inside one task are replaced by an exact, self-checked line diff marked `[reuse]`. |

Supporting files: `run_experiments.py` (evaluation runner; drives the unmodified Spartacus
harness and the provided `verify.py`), `run_main.sh` (the main experiment), `analyze.py`
(offline analyses, tables, figures), `tests/` (offline unit tests), `report/` (report source).
Nothing in the three required files reads the evaluation labels; the runner touches them only
by calling each dataset's `verify.py` as a subprocess.

## Design choices

* **LSH banding follows the threshold.** Datasets where the identity fields fully determine the
  answer (docs, citations and the corpus datasets) use tau = 0 and 64 bands x 2 rows, so
  paraphrased duplicates (Jaccard about 0.2) are still retrieved; the gate is the safety check.
  Tickets and bugs, where a free-text cue also decides the answer, use tau = 0.6 and 32 bands x 4
  rows. tau = 0.6 sits above the tickets hard-negative band (Jaccard about 0.5) and is the lowest
  value with no wrong reuse in the offline sweep (`results/sweep.json`).
* **Gate fields** (from each dataset README): tickets `product, error_code, platform`; bugs
  exception without module prefix, top frame, version series; docs identifier and status class;
  citations the five normalised graded values; corpus datasets `scenario, kind, target`.
* **Indexing.** Only answers that passed `verify.py` and were produced by the agent are indexed.
  Reused answers are not indexed again, so one wrong reuse cannot cause another.
* **Content reuse.** MinHash over number-masked shingles finds a similar earlier output
  (estimated Jaccard >= 0.8). The output is then replaced by unified-diff-style hunks with no
  context lines. It falls back to the original output if the diff does not rebuild the output
  exactly, if it saves less than 30%, or if the output is short (< 200 chars) or an error.

## Setup

```sh
git clone https://github.com/sahiljoshi515/Assignment2_COMP_580 ../Assignment2_COMP_580
git clone https://github.com/sahiljoshi515/Spartacus ../Spartacus
git clone https://github.com/ishity/comp580_assign2 && cd comp580_assign2
# API key(s): one KEY=value per line in ~/.config/spartacus/env, e.g. GEMINI_API_KEY=...
python3.12 -m venv .venv && .venv/bin/pip install matplotlib   # figures only
```

Python >= 3.9, standard library only (matplotlib for figures). The paths can be overridden
with `A2_ROOT` and `SPARTACUS_HOME`.

## Reproduce

```sh
python3.12 -m unittest discover tests                 # offline unit tests
python3.12 analyze.py content-sim                     # offline: content-reuse compression per scenario
LIMIT=10 KEYS="GEMINI_API_KEY GEMINI_API_KEY_3" ./run_until_done.sh   # main run (see below)
python3.12 analyze.py sweep                           # offline tau x gate sweep (uses baseline answers)
.venv/bin/python analyze.py report --limit 10         # tables + figures -> report/figures/
cd report && pixi exec tectonic report.tex            # report PDF
```

The main run covers the first 10 incoming tasks (by `seq`) of each of the 8 datasets under all
4 configurations. `run_until_done.sh` repeats `run_main.sh` until every stream is complete,
waiting for the free tier's daily quota between attempts. Every run resumes where the last one
stopped.

One configuration on its own:

```sh
python3.12 run_experiments.py --config both --datasets tickets hosts --limit 5 \
    --model gemini-3.5-flash-lite --seed 0 --max-turns 50 --budget-tokens 600000 \
    --rpm 14 --out results/example.jsonl
```

All four configurations use the same model (`gemini-3.5-flash-lite`), prompt, `max_turns=50`,
`budget_tokens=600000`, `enable_subagents=False`, `persist=False` and seed 0. `--rpm` keeps the
run under the free-tier quota (15 requests/minute per project). The time spent waiting on that
limit is subtracted from the reported wall time.
