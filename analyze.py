"""Offline analyses (no model calls) and the report's tables and figures.

    python3 analyze.py sweep        # task reuse: tau x gate -> reuse rate and precision
    python3 analyze.py content-sim  # content reuse: every scenario file read once, in order
    python3 analyze.py heldout      # task reuse on fresh streams from generate.py (other seeds)
    python3 analyze.py report       # table + figures from results/main_*.jsonl

The sweep replays each dataset's incoming stream in seq order. Reused answers
are graded with verify.py; a task that is not reused is indexed with the
answer the baseline agent produced for it when that answer passed (the same
rule as the online runner), or not at all if no baseline run exists yet.
"""

import argparse
import glob
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from content import ContentReuser
from policy import ReusePolicy
import run_experiments
from minhash import MinHasher, estimate_jaccard
from run_experiments import DEFAULT_DATASETS, env_dir, load_tasks, verify

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "report", "figures")
TAUS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CONTENT_TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
HELDOUT_SEEDS = [101, 202, 303]
CONFIG_ORDER = ["baseline", "task", "content", "both"]


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def baseline_answers():
    """tid -> answer for baseline tasks that passed (used to index tasks offline)."""
    return {(r["dataset"], r["tid"]): r["answer"]
            for path in glob.glob(os.path.join(RESULTS, "main_baseline*.jsonl"))
            for r in read_rows(path) if r["pass"]}


_verified = {}


def graded(dataset, tid, answer, scratch):
    key = (run_experiments.DATASETS_DIR, dataset, tid, json.dumps(answer, sort_keys=True))
    if key not in _verified:
        path = os.path.join(scratch, "answer.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(answer, handle)
        _verified[key] = verify(dataset, tid, path)
    return _verified[key]


def replay(dataset, tau, use_gate, known, scratch):
    """One offline pass of the task-reuse policy; returns per-task decision rows."""
    policy = ReusePolicy(dataset, env_dir(dataset), tau=tau, use_gate=use_gate)
    rows = []
    for task in load_tasks(dataset):
        t0 = time.perf_counter()
        answer, reason = policy.decide(task)
        lookup = time.perf_counter() - t0
        ok = graded(dataset, task["tid"], answer, scratch) if answer is not None else None
        rows.append({"tid": task["tid"], "seq": task["seq"], "reused": answer is not None,
                     "correct": ok, "reason": reason, "lookup_s": lookup})
        if answer is None and (dataset, task["tid"]) in known:
            policy.add(task, known[(dataset, task["tid"])])
    return rows


def key_replay(dataset, known, scratch):
    """Ablation without MinHash: reuse whenever the gate fields equal an indexed item's."""
    policy = ReusePolicy(dataset, env_dir(dataset))
    table = {gate: answer for gate, answer in policy.items.values()}  # latest item per key
    rows = []
    for task in load_tasks(dataset):
        gate = policy.spec["gate"](task, policy.venues)
        answer = table.get(gate)
        ok = graded(dataset, task["tid"], answer, scratch) if answer is not None else None
        rows.append({"reused": answer is not None, "correct": ok})
        if answer is None and (dataset, task["tid"]) in known:
            table[gate] = known[(dataset, task["tid"])]
    return rows


def tally(rows):
    reused = [r for r in rows if r["reused"]]
    good = sum(bool(r["correct"]) for r in reused)
    return {"tasks": len(rows), "reused": len(reused), "correct": good, "wrong": len(reused) - good}


def cmd_sweep(args):
    known = baseline_answers()
    out = []
    with tempfile.TemporaryDirectory() as scratch:
        for dataset in args.datasets:
            for use_gate in (True, False):
                for tau in TAUS:
                    rows = replay(dataset, tau, use_gate, known, scratch)
                    reused = [r for r in rows if r["reused"]]
                    good = sum(r["correct"] for r in reused)
                    out.append({"dataset": dataset, "gate": use_gate, "tau": tau, "tasks": len(rows),
                                "reused": len(reused), "correct": good, "wrong": len(reused) - good,
                                "mean_lookup_ms": 1000 * sum(r["lookup_s"] for r in rows) / len(rows)})
                    print("%-9s gate=%-5s tau=%.1f reused=%2d correct=%2d wrong=%2d" % (
                        dataset, use_gate, tau, len(reused), good, len(reused) - good), flush=True)
            # decision log at the configured tau: the source of the report's hard-negative examples
            rows = replay(dataset, None, True, known, scratch)
            with open(os.path.join(RESULTS, "decisions_%s.jsonl" % dataset), "w") as handle:
                for r in rows:
                    handle.write(json.dumps(r) + "\n")
            # ablation: the gate fields alone as a dictionary key, no MinHash
            out.append({"dataset": dataset, "gate": "key-only", "tau": None,
                        **tally(key_replay(dataset, known, scratch))})
    with open(os.path.join(RESULTS, "sweep.json"), "w") as handle:
        json.dump(out, handle, indent=1)


def cmd_heldout(args):
    """Task reuse on fresh streams made by each dataset's own generate.py with other seeds.

    The provided generator and verifier are copied, unmodified, into a temporary
    tree. Only the history is indexed (there are no agent answers for these
    tasks), and every reused answer is graded by the copied verify.py.
    """
    source = run_experiments.DATASETS_DIR
    out = []
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as scratch:
        for seed in args.seeds:
            tree = os.path.join(root, str(seed), "assignment2")
            datasets_dir = os.path.join(tree, "datasets")
            os.makedirs(datasets_dir)
            shutil.copy(os.path.join(source, "..", "__init__.py"), tree)
            for name in ("__init__.py", "common.py", "corpus.py"):
                shutil.copy(os.path.join(source, name), datasets_dir)
            for dataset in args.datasets:
                target = os.path.join(datasets_dir, dataset)
                subprocess.run([sys.executable, os.path.join(source, dataset, "generate.py"),
                                "--seed", str(seed), "--out", target], check=True, capture_output=True)
                shutil.copy(os.path.join(source, dataset, "verify.py"), target)
            run_experiments.DATASETS_DIR = datasets_dir
            try:
                for dataset in args.datasets:
                    for method, rows in (("policy", replay(dataset, None, True, {}, scratch)),
                                         ("key-only", key_replay(dataset, {}, scratch))):
                        out.append({"seed": seed, "dataset": dataset, "method": method, **tally(rows)})
                        print("seed=%d %-9s %-8s %s" % (seed, dataset, method, out[-1]), flush=True)
            finally:
                run_experiments.DATASETS_DIR = source
    with open(os.path.join(RESULTS, "heldout.json"), "w") as handle:
        json.dump(out, handle, indent=1)


def scenario_reads(dataset):
    """(scenario, [(relative path, read_file output)]) for every scenario, files sorted."""
    from spartacus.tools import core_tools
    scen_root = os.path.join(env_dir(dataset), "scenarios")
    for scen in sorted(os.listdir(scen_root)) if os.path.isdir(scen_root) else []:
        root = os.path.join(scen_root, scen)
        read = {t.name: t for t in core_tools(root)}["read_file"]
        files = sorted(os.path.relpath(os.path.join(b, f), root) for b, _, fs in os.walk(root) for f in fs)
        yield scen, [(rel, read.run(path=rel)) for rel in files]


def cmd_content_sim(args):
    """Every scenario: read_file on each file in sorted order, through ContentReuser.

    Also the threshold sensitivity (saved characters for each threshold) and, per
    file, the highest estimated Jaccard to any earlier file of its scenario.
    """
    out, sweep, best = [], [], {}
    hasher = MinHasher()
    for dataset in args.datasets:
        reads = list(scenario_reads(dataset))
        if not reads:
            continue
        for scen, outputs in reads:
            reuser = ContentReuser()
            for rel, text in outputs:
                for _ in range(2 if args.reread else 1):
                    reuser.process("read_file(%s)" % rel, text)
            out.append({"dataset": dataset, "scenario": scen, "files": len(outputs), **reuser.stats})
            sigs = [hasher.text_signature(text, mask_numbers=True) for _, text in outputs]
            best.setdefault(dataset, []).extend(
                max(estimate_jaccard(sigs[i], sigs[j]) for j in range(i)) for i in range(1, len(sigs)))
        for threshold in CONTENT_TAUS:
            cin = cout = 0
            for scen, outputs in reads:
                reuser = ContentReuser(threshold=threshold)
                for rel, text in outputs:
                    reuser.process("read_file(%s)" % rel, text)
                cin, cout = cin + reuser.stats["chars_in"], cout + reuser.stats["chars_out"]
            sweep.append({"dataset": dataset, "threshold": threshold, "saved": 100.0 * (1 - cout / cin)})
        rows = [r for r in out if r["dataset"] == dataset]
        cin, cout = sum(r["chars_in"] for r in rows), sum(r["chars_out"] for r in rows)
        print("%-9s scenarios=%d files/scn=%.1f chars_in=%d saved=%.1f%% diffed=%d low_savings=%d "
              "ms/output=%.2f" % (dataset, len(rows), sum(r["files"] for r in rows) / len(rows), cin,
                                  100 * (1 - cout / cin), sum(r["diffed"] for r in rows),
                                  sum(r["low_savings"] for r in rows),
                                  1000 * sum(r["seconds"] for r in rows) / sum(r["outputs"] for r in rows)))
        print("%-9s best earlier-file J: median %.2f max %.2f; saved by threshold: %s" % (
            dataset, statistics.median(best[dataset]), max(best[dataset]),
            " ".join("%.1f:%.1f%%" % (r["threshold"], r["saved"]) for r in sweep if r["dataset"] == dataset)))
    with open(os.path.join(RESULTS, "content_sim.json"), "w") as handle:
        json.dump(out, handle, indent=1)
    with open(os.path.join(RESULTS, "content_sweep.json"), "w") as handle:
        json.dump({"sweep": sweep, "best_jaccard": {d: {"median": statistics.median(v), "max": max(v)}
                                                    for d, v in best.items()}}, handle, indent=1)


def wilson(passed, n, z=1.96):
    """95% Wilson score interval for a pass rate, in percent."""
    if not n:
        return 0.0, 0.0
    p = passed / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return 100 * (centre - half), 100 * (centre + half)


def summarize(rows):
    n = len(rows)
    total = lambda k: sum(r.get(k) or 0 for r in rows)
    ran = [r for r in rows if not r["reused"]]
    return {"n": n, "acc": 100.0 * sum(r["pass"] for r in rows) / n if n else 0.0,
            "ci": wilson(sum(r["pass"] for r in rows), n),
            "ran": len(ran), "ran_pass": sum(r["pass"] for r in ran),
            "reused_pass": sum(r["pass"] for r in rows if r["reused"]),
            "reused": sum(r["reused"] for r in rows), "tool_calls": total("tool_calls"),
            "requests": total("model_requests"), "input": total("input_tokens"),
            "time": total("wall_time_s"), "overhead": total("minhash_overhead_s"),
            "chars_saved": total("chars_saved"), "compressions": total("content_compressions"),
            "errors": sum(1 for r in rows if r.get("error"))}


def load_main(prefix, limit=None):
    """{config: {dataset: [rows]}}: the first ``limit`` tasks by seq, present in every config."""
    by = {c: {} for c in CONFIG_ORDER}
    for c in CONFIG_ORDER:
        paths = sorted(glob.glob(os.path.join(RESULTS, "%s%s*.jsonl" % (prefix, c))))
        for r in (row for path in paths for row in read_rows(path)):
            by[c].setdefault(r["dataset"], []).append(r)
    datasets = [d for d in DEFAULT_DATASETS if all(d in by[c] for c in CONFIG_ORDER)]
    for d in datasets:
        common = set.intersection(*({r["tid"] for r in by[c][d]} for c in CONFIG_ORDER))
        if limit:
            common &= {t["tid"] for t in load_tasks(d)[:limit]}
        for c in CONFIG_ORDER:
            by[c][d] = sorted((r for r in by[c][d] if r["tid"] in common), key=lambda r: r["seq"])
    return by, datasets


def cmd_report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False})
    os.makedirs(FIGURES, exist_ok=True)
    by, datasets = load_main(args.prefix, args.limit)
    S = {c: {d: summarize(by[c][d]) for d in datasets} for c in CONFIG_ORDER}
    ALL = {c: summarize([r for d in datasets for r in by[c][d]]) for c in CONFIG_ORDER}
    marker = {"baseline": "o", "task": "s", "content": "^", "both": "D"}
    # one fixed colour per configuration in every figure (colourblind-checked palette)
    color = {"baseline": "#257de0", "task": "#f47230", "content": "#00b894", "both": "#6a4ce2"}
    cut = lambda c, d, k="input": 100.0 * (1 - S[c][d][k] / S["baseline"][d][k]) if S["baseline"][d][k] else 0.0

    # --- tables (LaTeX) ----------------------------------------------------------
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"Config & Acc.\ (\%) & 95\% CI & Reused (pass) & Agent runs (pass) & Tool calls & Requests"
             r" & Input tokens & Time (s) \\", r"\midrule"]
    for c in CONFIG_ORDER:
        a = ALL[c]
        lines.append(r"%s & %.1f & %.0f--%.0f & %d (%d) & %d (%d) & %d & %d & %s & %.0f \\" % (
            c, a["acc"], a["ci"][0], a["ci"][1], a["reused"], a["reused_pass"], a["ran"], a["ran_pass"],
            a["tool_calls"], a["requests"], "{:,}".format(a["input"]), a["time"]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(FIGURES, "table_overall.tex"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    lines = [r"\begin{tabular}{l" + "rrrr" * 4 + "}", r"\toprule",
             r" & \multicolumn{4}{c}{Accuracy (\%)} & \multicolumn{4}{c}{Input tokens (K)}"
             r" & \multicolumn{4}{c}{Tool calls / task} & \multicolumn{4}{c}{Time / task (s)} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}\cmidrule(lr){14-17}",
             r"Dataset" + r" & B & T & C & TC" * 4 + r" \\", r"\midrule"]
    for d in datasets:
        lines.append(r"%s & %s & %s & %s & %s \\" % (
            d, " & ".join("%.0f" % S[c][d]["acc"] for c in CONFIG_ORDER),
            " & ".join("%.0f" % (S[c][d]["input"] / 1000) for c in CONFIG_ORDER),
            " & ".join("%.1f" % (S[c][d]["tool_calls"] / S[c][d]["n"]) for c in CONFIG_ORDER),
            " & ".join("%.1f" % (S[c][d]["time"] / S[c][d]["n"]) for c in CONFIG_ORDER)))
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(FIGURES, "table_datasets.tex"), "w") as handle:
        handle.write("\n".join(lines) + "\n")

    # --- numbers the text quotes, as macros ---------------------------------------
    macros = {}
    for c in CONFIG_ORDER:
        a, name = ALL[c], c.capitalize()
        macros["Acc" + name] = "%.1f" % a["acc"]
        macros["Tok" + name] = "{:,}".format(a["input"])
        macros["Calls" + name] = str(a["tool_calls"])
        macros["Req" + name] = str(a["requests"])
        macros["Time" + name] = "%.0f" % a["time"]
        macros["Reused" + name] = str(a["reused"])
        macros["Overhead" + name] = "%.1f" % a["overhead"]
        macros["Errors" + name] = str(a["errors"])
        if c != "baseline":
            macros["Cut" + name] = "%.1f" % (100 * (1 - a["input"] / ALL["baseline"]["input"]))
            macros["CallCut" + name] = "%.1f" % (100 * (1 - a["tool_calls"] / ALL["baseline"]["tool_calls"]))
            macros["TimeCut" + name] = "%.1f" % (100 * (1 - a["time"] / ALL["baseline"]["time"]))
            macros["Inc" + name] = "%.1f" % (100 * (a["input"] / ALL["baseline"]["input"] - 1))
            macros["TimeInc" + name] = "%.1f" % (100 * (a["time"] / ALL["baseline"]["time"] - 1))
    macros["Tasks"] = str(ALL["baseline"]["n"])
    macros["Limit"] = str(args.limit)
    reused_rows = [r for c in ("task", "both") for d in datasets for r in by[c][d] if r["reused"]]
    macros["ReuseWrong"] = str(sum(not r["pass"] for r in reused_rows))
    macros["ReuseTotal"] = str(len(reused_rows))
    macros["ReqPerRun"] = "%.0f" % (sum(a["requests"] for a in ALL.values()) / sum(a["ran"] for a in ALL.values()))
    for c in ("content", "both"):  # online content reuse, over the runs where the agent ran
        runs = [r for d in datasets for r in by[c][d] if not r["reused"]]
        name = "On" + c.capitalize()
        macros[name + "Runs"] = str(len(runs))
        macros[name + "Folded"] = str(sum(bool(r["content_compressions"]) for r in runs))
        macros[name + "Saved"] = "%.1f" % (100.0 * sum(r["chars_saved"] for r in runs)
                                          / max(1, sum(r["chars_in"] for r in runs)))
        macros[name + "Fails"] = str(sum(not r["pass"] for r in runs))
        macros[name + "FailsFolded"] = str(sum(not r["pass"] and bool(r["content_compressions"])
                                               for r in runs))
    for d in datasets:
        key = "".join(ch for ch in d.capitalize() if ch.isalpha())
        macros["BaseTok" + key] = "%.0f" % (S["baseline"][d]["input"] / S["baseline"][d]["n"] / 1000)
        macros["ReusedTask" + key] = str(S["task"][d]["reused"])
        for c in ("task", "content", "both"):
            macros["Cut%s%s" % (c.capitalize(), key)] = "%.1f" % cut(c, d)
    # offline results: the sweep at each dataset's configured tau, and content-sim savings
    from policy import DATASETS
    sweep = json.load(open(os.path.join(RESULTS, "sweep.json")))
    at = lambda d, gate, tau: next(r for r in sweep if r["dataset"] == d and r["gate"] == gate
                                   and abs(r["tau"] - tau) < 1e-9)
    off = [at(d, True, DATASETS[d]["tau"]) for d in DEFAULT_DATASETS]
    nog = [at(d, False, DATASETS[d]["tau"]) for d in DEFAULT_DATASETS]
    macros["OffTasks"] = str(sum(r["tasks"] for r in off))
    macros["OffReused"] = str(sum(r["reused"] for r in off))
    macros["OffWrong"] = str(sum(r["wrong"] for r in off))
    macros["OffRate"] = "%.1f" % (100.0 * sum(r["reused"] for r in off) / sum(r["tasks"] for r in off))
    macros["OffNoGateReused"] = str(sum(r["reused"] for r in nog))
    macros["OffNoGateWrong"] = str(sum(r["wrong"] for r in nog))
    macros["OffLookupMs"] = "%.2f" % (sum(r["mean_lookup_ms"] for r in off) / len(off))
    for r in off:
        key = r["dataset"].capitalize()
        macros["OffReused" + key] = str(r["reused"])
        macros["OffTasks" + key] = str(r["tasks"])
    t = lambda tau, gate: at("tickets", gate, tau)
    macros["TicketsFiveReused"], macros["TicketsFiveWrong"] = str(t(0.5, True)["reused"]), str(t(0.5, True)["wrong"])
    macros["TicketsZeroWrong"] = str(t(0.0, True)["wrong"])
    sim = json.load(open(os.path.join(RESULTS, "content_sim.json")))
    for d in sorted({r["dataset"] for r in sim}):
        rows = [r for r in sim if r["dataset"] == d]
        macros["Sim" + d.capitalize()] = "%.1f" % (100 * (1 - sum(r["chars_out"] for r in rows)
                                                         / sum(r["chars_in"] for r in rows)))
        macros["SimMs" + d.capitalize()] = "%.1f" % (1000 * sum(r["seconds"] for r in rows)
                                                      / sum(r["outputs"] for r in rows))
    # ablation (gate fields as a dictionary key, no MinHash) and held-out streams
    held = json.load(open(os.path.join(RESULTS, "heldout.json")))
    seeds = sorted({r["seed"] for r in held})
    keyonly = {r["dataset"]: r for r in sweep if r["gate"] == "key-only"}
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & & \multicolumn{2}{c}{Provided stream} & \multicolumn{2}{c}{Held-out (%d seeds)} \\" % len(seeds),
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Dataset & $\tau$ & policy & key only & policy & key only \\", r"\midrule"]
    cell = lambda r: "%d / %d" % (r["reused"], r["wrong"])
    for d in DEFAULT_DATASETS:
        h = {m: {k: sum(r[k] for r in held if r["dataset"] == d and r["method"] == m)
                 for k in ("reused", "wrong")} for m in ("policy", "key-only")}
        lines.append(r"%s & %.1f & %s & %s & %s & %s \\" % (
            d, DATASETS[d]["tau"], cell(at(d, True, DATASETS[d]["tau"])), cell(keyonly[d]),
            cell(h["policy"]), cell(h["key-only"])))
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(FIGURES, "table_ablation.tex"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    macros["HeldSeeds"] = ", ".join(map(str, seeds))
    for m, name in (("policy", "Policy"), ("key-only", "Key")):
        for group, sets in (("Gate", [d for d in DEFAULT_DATASETS if DATASETS[d]["tau"] == 0]),
                            ("Cue", [d for d in DEFAULT_DATASETS if DATASETS[d]["tau"] > 0])):
            rows = [r for r in held if r["method"] == m and r["dataset"] in sets]
            macros["Held%s%sReused" % (name, group)] = str(sum(r["reused"] for r in rows))
            macros["Held%s%sWrong" % (name, group)] = str(sum(r["wrong"] for r in rows))
    for group, sets in (("Gate", [d for d in DEFAULT_DATASETS if DATASETS[d]["tau"] == 0]),
                        ("Cue", [d for d in DEFAULT_DATASETS if DATASETS[d]["tau"] > 0])):
        macros["Off%sReused" % group] = str(sum(at(d, True, DATASETS[d]["tau"])["reused"] for d in sets))
        macros["OffKey%sReused" % group] = str(sum(keyonly[d]["reused"] for d in sets))
        macros["OffKey%sWrong" % group] = str(sum(keyonly[d]["wrong"] for d in sets))
    # content reuse threshold sensitivity and how similar the files really are
    csweep = json.load(open(os.path.join(RESULTS, "content_sweep.json")))
    for d, stats in csweep["best_jaccard"].items():
        macros["BestJMed" + d.capitalize()] = "%.2f" % stats["median"]
        macros["BestJMax" + d.capitalize()] = "%.2f" % stats["max"]
    ths = sorted({r["threshold"] for r in csweep["sweep"]})
    sim_sets = [d for d in DEFAULT_DATASETS if d in csweep["best_jaccard"]]
    lines = [r"\begin{tabular}{l" + "r" * len(ths) + "}", r"\toprule",
             r"Dataset & " + " & ".join("%.1f" % t for t in ths) + r" \\", r"\midrule"]
    for d in sim_sets:
        by_t = {r["threshold"]: r["saved"] for r in csweep["sweep"] if r["dataset"] == d}
        lines.append(d + " & " + " & ".join("%.1f" % by_t[t] for t in ths) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(FIGURES, "table_content_threshold.tex"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    for c in CONFIG_ORDER:
        macros["CiLow" + c.capitalize()], macros["CiHigh" + c.capitalize()] = ("%.0f" % v for v in ALL[c]["ci"])
        macros["Ran" + c.capitalize()] = str(ALL[c]["ran"])
        macros["RanPass" + c.capitalize()] = str(ALL[c]["ran_pass"])
        macros["RanAcc" + c.capitalize()] = "%.1f" % (100.0 * ALL[c]["ran_pass"] / max(1, ALL[c]["ran"]))
    # API route: the same model was reached through two providers (rows record "route")
    route_of = lambda r: r.get("route", "gemini")
    routes = sorted({route_of(r) for c in CONFIG_ORDER for d in datasets for r in by[c][d]})
    if len(routes) > 1:
        lines = [r"\begin{tabular}{l" + "rrrrr" * len(routes) + "}", r"\toprule",
                 " & " + " & ".join(r"\multicolumn{5}{c}{%s}" % r.replace("openrouter", "OpenRouter")
                                    .replace("gemini", "Google API") for r in routes) + r" \\",
                 "".join(r"\cmidrule(lr){%d-%d}" % (2 + 5 * i, 6 + 5 * i) for i in range(len(routes))),
                 "Config" + r" & rows & runs & acc.\ (\%) & s / run & K tok / run" * len(routes) + r" \\",
                 r"\midrule"]
        for c in CONFIG_ORDER:
            cells = []
            for route in routes:
                rows = [r for d in datasets for r in by[c][d] if route_of(r) == route]
                ran = [r for r in rows if not r["reused"]]
                mean = lambda k: sum(r[k] for r in ran) / len(ran) if ran else 0.0
                cells.append("%d & %d & %.0f & %.1f & %.0f" % (
                    len(rows), len(ran), 100.0 * sum(r["pass"] for r in ran) / max(1, len(ran)),
                    mean("wall_time_s"), mean("input_tokens") / 1000))
                macros["Route%s%s" % (route.capitalize(), c.capitalize())] = str(len(rows))
            lines.append(c + " & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(FIGURES, "table_route.tex"), "w") as handle:
            handle.write("\n".join(lines) + "\n")
        macros["RouteOther"] = str(sum(route_of(r) != "gemini" for c in CONFIG_ORDER
                                       for d in datasets for r in by[c][d]))
        macros["RouteOtherRuns"] = str(sum(route_of(r) != "gemini" and not r["reused"]
                                           for c in CONFIG_ORDER for d in datasets for r in by[c][d]))
    with open(os.path.join(FIGURES, "numbers.tex"), "w") as handle:
        for k, v in sorted(macros.items()):
            handle.write("\\newcommand{\\num%s}{%s}\n" % (k, v))

    # --- Figure 1: efficiency vs correctness -------------------------------------
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for c in CONFIG_ORDER:
        xs = [cut(c, d) for d in datasets]
        ys = [S[c][d]["acc"] for d in datasets]
        ax.scatter(xs, ys, marker=marker[c], facecolor=color[c], edgecolor="white", linewidth=0.8, s=40, label=c, zorder=3)
    placed = []  # label the "both" points; move a label up if it would hit an earlier one
    for d in sorted(datasets, key=lambda d: cut("both", d)):
        x, y = cut("both", d), S["both"][d]["acc"]
        clash = any(abs(x - px) < 12 and py == y and low for px, py, low in placed)
        placed.append((x, y, not clash))
        ax.annotate(d, (x, y), fontsize=6, xytext=(3, 4 if clash else -7), textcoords="offset points")
    ax.set_xlabel("Input-token reduction vs. baseline (%)")
    ax.set_ylabel("Task accuracy (%)")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig1_efficiency_vs_correctness.pdf"))

    # --- Figure 2: similarity threshold sweep ------------------------------------
    sweep = json.load(open(os.path.join(RESULTS, "sweep.json")))
    sweep_sets = [d for d in DEFAULT_DATASETS if any(r["dataset"] == d for r in sweep)]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6), sharex=True)
    for ax, d in zip(axes.flat, sweep_sets):
        for gate, style in ((True, "-"), (False, "--")):
            pts = sorted((r for r in sweep if r["dataset"] == d and r["gate"] == gate), key=lambda r: r["tau"])
            taus = [r["tau"] for r in pts]
            ax.plot(taus, [r["correct"] for r in pts], style, marker="o", ms=3, color="#257de0",
                    label="correct reuses" + ("" if gate else " (no gate)"))
            ax.plot(taus, [r["wrong"] for r in pts], style, marker="x", ms=4, color="#f47230",
                    label="wrong reuses" + ("" if gate else " (no gate)"))
        ax.set_title(d, fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel(r"threshold $\tau$")
    for ax in axes[:, 0]:
        ax.set_ylabel("tasks")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(FIGURES, "fig2_threshold.pdf"))

    # --- Figure 3: token reduction per dataset -----------------------------------
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    width = 0.27
    for i, c in enumerate(("task", "content", "both")):
        xs = [j + (i - 1) * width for j in range(len(datasets))]
        ax.bar(xs, [cut(c, d) for d in datasets], width, label=c, color=color[c],
               edgecolor="white", linewidth=0.8)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(datasets)
    ax.set_ylabel("Input-token reduction (%)")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig3_datasets.pdf"))

    # --- Figure 4: overhead vs savings -------------------------------------------
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    for i, c in enumerate(("task", "content", "both")):
        xs = [j + (i - 1) * width for j in range(len(datasets))]
        saved = [max(S["baseline"][d]["time"] - S[c][d]["time"], 0.01) for d in datasets]
        over = [max(S[c][d]["overhead"], 1e-3) for d in datasets]
        ax.bar(xs, saved, width, color=color[c], edgecolor="white", linewidth=0.8, alpha=0.85,
               label="%s: time saved" % c)
        ax.scatter(xs, over, marker=marker[c], color=color[c], edgecolor="black", linewidth=0.5, s=18, zorder=3, label="%s: MinHash overhead" % c)
    ax.set_yscale("log")
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(datasets)
    ax.set_ylabel("seconds (log scale)")
    ax.legend(fontsize=6, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig4_overhead.pdf"))

    for c in CONFIG_ORDER:
        a = ALL[c]
        print("%-8s n=%d acc=%.1f reused=%d calls=%d req=%d in=%d time=%.0f overhead=%.2f errors=%d" % (
            c, a["n"], a["acc"], a["reused"], a["tool_calls"], a["requests"], a["input"], a["time"],
            a["overhead"], a["errors"]))
    for d in datasets:
        print("%-9s " % d + "  ".join("%s acc=%.0f in=%dK" % (c[:4], S[c][d]["acc"], S[c][d]["input"] // 1000)
                                     for c in CONFIG_ORDER))


def main():
    sys.path.insert(0, os.environ.get("SPARTACUS_HOME", os.path.join(HERE, "..", "Spartacus")))
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["sweep", "content-sim", "heldout", "report"])
    parser.add_argument("--seeds", nargs="+", type=int, default=HELDOUT_SEEDS, help="heldout: generator seeds")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--reread", action="store_true", help="content-sim: read every file twice")
    parser.add_argument("--limit", type=int, default=10, help="report: first N tasks by seq per dataset")
    parser.add_argument("--prefix", default="main_", help="report: results/<prefix><config>.jsonl")
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    {"sweep": cmd_sweep, "content-sim": cmd_content_sim, "heldout": cmd_heldout,
     "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
