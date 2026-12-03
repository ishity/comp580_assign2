# COMP 480/580 Assignment 2: MinHash for Efficient Agent Trajectories

`minhash.py`, `policy.py` and `content.py` are the implementation. `run_experiments.py` runs the
unmodified Spartacus harness and `verify.py` on each task; `analyze.py` makes the tables and figures.

## Reproduction

```sh
git clone https://github.com/sahiljoshi515/Assignment2_COMP_580
git clone https://github.com/sahiljoshi515/Spartacus
git clone https://github.com/ishity/comp580_assign2 && cd comp580_assign2
mkdir -p ~/.config/spartacus && echo "GEMINI_API_KEY=<your key>" >> ~/.config/spartacus/env
pip install matplotlib                     # figures only; everything else is standard library
python3 -m unittest discover tests         # unit tests (no API calls)

# main run: first 10 tasks of 8 datasets, 4 configurations
for c in baseline task content both; do
  python3 run_experiments.py --config $c --limit 10 --seed 0 --workers 8 --rpm 14 \
      --resume --out "results/main_$c.{dataset}.jsonl"
done

python3 analyze.py sweep                   # offline threshold x gate sweep (no API calls)
python3 analyze.py content-sim             # offline content-reuse simulation (no API calls)
python3 analyze.py heldout                 # held-out streams for Table 3 (no API calls)
python3 analyze.py report --limit 10       # tables and figures -> report/figures/
```

The harness and datasets are expected next to this repository (override with `A2_ROOT` and
`SPARTACUS_HOME`). All configurations use `gemini-3.5-flash-lite`, `max_turns=50`,
`budget_tokens=600000`, no sub-agents and seed 0. `--rpm 14` stays under the free tier's
15 requests per minute. If the daily quota runs out, the run stops; the same command resumes it.

`results/` holds the run outputs used in the report; `results/mixed_route/` holds an earlier,
superseded pass that partly used OpenRouter (`--route openrouter`), kept for reference.
