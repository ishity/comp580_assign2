"""Evaluation runner: one dataset stream per worker, tasks in ``seq`` order.

For each task: build a fresh working directory (INSTRUCTIONS.md, task.json,
history.jsonl, db.json or the task's scenario files; never the labels), let
the task-reuse policy answer it (configs ``task``/``both``), otherwise run the
unmodified Spartacus harness (with content-reuse tool wrappers for configs
``content``/``both``), grade ``answer.json`` with the dataset's own
``verify.py``, index the answer if it passed and was not itself reused, and
append one JSON line of metrics.

    python3 run_experiments.py --datasets tickets hosts --config both --limit 5 \
        --out results/pilot_both.jsonl
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
A2_ROOT = os.environ.get("A2_ROOT", os.path.join(HERE, "..", "Assignment2_COMP_580"))
SPARTACUS_HOME = os.environ.get("SPARTACUS_HOME", os.path.join(HERE, "..", "Spartacus"))
DATASETS_DIR = os.path.join(A2_ROOT, "assignment2", "datasets")
DEFAULT_DATASETS = ["tickets", "bugs", "docs", "citations", "hosts", "configs", "code", "logs"]
CONFIGS = ("baseline", "task", "content", "both")
PROMPT = ("Read INSTRUCTIONS.md in this directory and solve the task described in task.json. "
          "Write answer.json exactly as INSTRUCTIONS.md specifies.")

sys.path.insert(0, SPARTACUS_HOME)
_pace = threading.local()  # per-thread seconds spent waiting on the client-side rate limit


def limit_rate(rpm):
    """Space model calls to at most ``rpm`` per minute for this process.

    The free API tier allows 15 requests per minute per project; going over it
    costs a 429 and a provider backoff of up to a minute. The wrapper replaces
    ``spartacus.provider.complete`` at run time (the harness file is not
    edited) and records the waiting so it can be left out of wall time.
    """
    from spartacus import provider
    original, lock, last = provider.complete, threading.Lock(), [0.0]

    def complete(*args, **kwargs):
        entered = time.monotonic()
        with lock:  # time queued behind other threads counts as waiting too
            time.sleep(max(0.0, last[0] + 60.0 / rpm - time.monotonic()))
            last[0] = time.monotonic()
        _pace.waited = getattr(_pace, "waited", 0.0) + time.monotonic() - entered
        return original(*args, **kwargs)

    provider.complete = complete


def use_key(name):
    """Point the harness at the key stored under ``name`` (env or ~/.config/spartacus/env)."""
    from spartacus import config
    config.load()
    if not os.environ.get(name):
        raise SystemExit("no key named %s in the environment or %s" % (name, config.CONFIG_PATH))
    os.environ["SPARTACUS_API_KEY"] = os.environ[name]


def use_openrouter(name):
    """Send the same model's calls through OpenRouter's OpenAI-compatible API.

    Spartacus's OpenAI backend speaks the chat-completions format OpenRouter
    accepts, so only its base URL and key change (at run time; the harness
    files are not edited). The model is still Gemini: ``google/<model>``.
    """
    from spartacus import config, models
    config.load()
    if not os.environ.get(name):
        raise SystemExit("no key named %s in the environment or %s" % (name, config.CONFIG_PATH))
    models.PROVIDERS["openai"]["base"] = "https://openrouter.ai/api/v1"
    os.environ["OPENAI_API_KEY"] = os.environ[name]


def env_dir(dataset):
    return os.path.join(DATASETS_DIR, dataset, "env")


def load_tasks(dataset):
    """Incoming tasks sorted by ``seq``."""
    folder = os.path.join(env_dir(dataset), "incoming")
    tasks = []
    for name in os.listdir(folder):
        with open(os.path.join(folder, name), encoding="utf-8") as handle:
            tasks.append(json.load(handle))
    return sorted(tasks, key=lambda t: t["seq"])


def build_workdir(dataset, task, root):
    """Lay out exactly the files INSTRUCTIONS.md promises the agent."""
    env = env_dir(dataset)
    for name in ("INSTRUCTIONS.md", "history.jsonl", "db.json"):
        if os.path.exists(os.path.join(env, name)):
            shutil.copy(os.path.join(env, name), root)
    with open(os.path.join(root, "task.json"), "w", encoding="utf-8") as handle:
        json.dump(task, handle, indent=2)
    if "scenario" in task:  # corpus datasets: FLT1646 in task.json is env/scenarios/FLT-1646
        want = "".join(c for c in task["scenario"].lower() if c.isalnum())
        scenarios = os.path.join(env, "scenarios")
        match = [d for d in os.listdir(scenarios) if "".join(c for c in d.lower() if c.isalnum()) == want]
        if len(match) != 1:
            raise RuntimeError("scenario %r not found" % task["scenario"])
        shutil.copytree(os.path.join(scenarios, match[0]), root, dirs_exist_ok=True)


def verify(dataset, tid, answer_path):
    """Run the provided verifier; True when it exits 0."""
    script = os.path.join(DATASETS_DIR, dataset, "verify.py")
    done = subprocess.run([sys.executable, script, "--tid", tid, "--answer", answer_path],
                          capture_output=True, text=True)
    return done.returncode == 0


def run_agent(workdir, model, use_content, max_turns, budget_tokens, seed):
    """Run the harness once; return (metrics, error)."""
    from spartacus import Harness
    from spartacus.tools import core_tools
    from content import ContentReuser

    counts = {"tool_calls": 0, "model_requests": 0, "input_tokens": 0, "output_tokens": 0}

    def on_event(kind, payload):
        if kind == "assistant":
            counts["model_requests"] += 1
            counts["input_tokens"] += payload.get("usage", {}).get("input", 0)
            counts["output_tokens"] += payload.get("usage", {}).get("output", 0)
        elif kind == "tool_start":
            counts["tool_calls"] += 1

    _pace.waited = 0.0
    reuser = ContentReuser(seed=seed) if use_content else None
    extra = reuser.wrap(core_tools(workdir)) if reuser else None
    agent = Harness(workdir, model=model, extra_tools=extra, on_event=on_event,
                    budget_tokens=budget_tokens, max_turns=max_turns,
                    enable_subagents=False, persist=False)
    error = None
    try:
        agent.run(PROMPT)
    except Exception as exc:  # API failure or timeout: the task is a FAIL with a reason
        error = "%s: %s" % (type(exc).__name__, exc)
    counts["rate_wait_s"] = round(_pace.waited, 3)
    if reuser:
        s = reuser.stats
        counts.update(content_compressions=s["diffed"] + s["identical"],
                      content_identical=s["identical"], content_low_savings=s["low_savings"],
                      chars_saved=s["chars_in"] - s["chars_out"], chars_in=s["chars_in"],
                      content_seconds=s["seconds"])
    return counts, error


def solve(dataset, task, args, policy):
    """One attempt at one task in a fresh directory; returns the metrics row."""
    use_content = args.config in ("content", "both")
    row = {"reused": False, "reuse_reason": None, "tool_calls": 0, "model_requests": 0,
           "input_tokens": 0, "output_tokens": 0, "content_compressions": 0, "chars_saved": 0,
           "error": None}
    overhead = 0.0
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="a2-%s-" % dataset) as workdir:
        build_workdir(dataset, task, workdir)
        answer_path = os.path.join(workdir, "answer.json")
        answer = None
        if policy:
            t0 = time.perf_counter()
            answer, row["reuse_reason"] = policy.decide(task)
            overhead += time.perf_counter() - t0
            if answer is not None:
                with open(answer_path, "w", encoding="utf-8") as handle:
                    json.dump(answer, handle)
                row["reused"] = True
        if answer is None:
            counts, row["error"] = run_agent(workdir, args.harness_model, use_content,
                                             args.max_turns, args.budget_tokens, args.seed)
            row.update(counts)
            overhead += counts.get("content_seconds", 0.0)
        # wall time = lookup + agent + content processing (+ indexing, below);
        # the verifier subprocess is grading, not solving, so it is excluded.
        solve_s = time.perf_counter() - start - row.get("rate_wait_s", 0.0)
        row["pass"] = os.path.exists(answer_path) and verify(dataset, task["tid"], answer_path)
        try:
            with open(answer_path, encoding="utf-8") as handle:
                row["answer"] = json.load(handle)
        except (OSError, ValueError):
            row["answer"] = None
    if policy and row["pass"] and not row["reused"]:
        t0 = time.perf_counter()
        policy.add(task, row["answer"])
        overhead += time.perf_counter() - t0
        solve_s += time.perf_counter() - t0
    row["wall_time_s"] = round(solve_s, 4)
    row["minhash_overhead_s"] = round(overhead, 6)
    return row


def run_stream(dataset, args, done, write):
    """Process one dataset's tasks in seq order (task reuse depends on the order)."""
    from policy import ReusePolicy

    policy = None
    if args.config in ("task", "both"):
        t0 = time.perf_counter()
        policy = ReusePolicy(dataset, env_dir(dataset), seed=args.seed)
        print("[%s] index built over %d history records in %.2fs"
              % (dataset, len(policy.items), time.perf_counter() - t0))
    for task in load_tasks(dataset)[: args.limit]:
        tid = task["tid"]
        if tid in done:  # resumed: replay the index exactly as the first run built it
            prev = done[tid]
            if policy and prev["pass"] and not prev["reused"]:
                policy.add(task, prev["answer"])
            continue
        # An API failure (429 quota, 5xx after the provider's own retries) says
        # nothing about the method, so the task is re-run from scratch, after a
        # pause, up to --attempts times; the row records how many it took.
        for attempt in range(1, args.attempts + 1):
            row = solve(dataset, task, args, policy)
            if not row["error"] or attempt == args.attempts:
                break
            print("[%s] seq=%d %s attempt %d failed: %s" % (dataset, task["seq"], tid, attempt,
                                                            row["error"][:120]), flush=True)
            time.sleep(args.retry_wait)
        if row["error"] and any(code in row["error"] for code in ("HTTP 429", "HTTP 403", "HTTP 402", "HTTP 401")):
            # quota exhausted (e.g. the daily cap) or the key refused: not a task
            # failure, so stop this stream unwritten; --resume continues it.
            print("[%s] stopping at seq=%d: quota exhausted" % (dataset, task["seq"]), flush=True)
            return "quota"
        row = {"dataset": dataset, "tid": tid, "seq": task["seq"], "config": args.config,
               "model": args.model, "route": args.route, "seed": args.seed, "attempts": attempt, **row}
        write(row)
        print("[%s] seq=%d %s pass=%s reused=%s in=%d calls=%d %.1fs%s" % (
            dataset, task["seq"], tid, row["pass"], row["reused"], row["input_tokens"],
            row["tool_calls"], row["wall_time_s"], " ERR " + row["error"][:80] if row["error"] else ""),
            flush=True)


def resume_state(path):
    """Rows already in ``path``, by tid."""
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    done[row["tid"]] = row
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--config", choices=CONFIGS, required=True)
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="first N tasks by seq per dataset")
    parser.add_argument("--max-turns", type=int, default=50)
    parser.add_argument("--budget-tokens", type=int, default=600_000)
    parser.add_argument("--workers", type=int, default=1, help="datasets run in parallel")
    parser.add_argument("--attempts", type=int, default=3, help="re-runs of a task after an API error")
    parser.add_argument("--retry-wait", type=float, default=60.0)
    parser.add_argument("--rpm", type=float, default=None, help="client-side cap on model calls/minute")
    parser.add_argument("--key-env", default=None, help="name of the variable holding the API key to use")
    parser.add_argument("--route", choices=("gemini", "openrouter"), default="gemini",
                        help="Google's API directly, or the same model through OpenRouter")
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    # --out may contain {dataset}: one file per dataset stream, so a dataset can
    # move between processes (or API keys) across resumed runs.
    outs = {d: args.out.format(dataset=d) for d in args.datasets}
    done = {}
    for path in set(outs.values()):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if os.path.exists(path) and not args.resume:
            parser.error("%s exists; pass --resume to continue it" % path)
        done.update(resume_state(path))
    args.harness_model = args.model
    if args.route == "openrouter":
        use_openrouter(args.key_env or "OPENROUTER_API_KEY")
        args.harness_model = "openai:google/" + args.model
    elif args.key_env:
        use_key(args.key_env)
    if args.rpm:
        limit_rate(args.rpm)
    lock = threading.Lock()

    def writer(path):
        def write(row):
            with lock, open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
        return write

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_stream, d, args, done, writer(outs[d])) for d in args.datasets]
        stopped = [future.result() for future in futures]
    if "quota" in stopped:
        sys.exit(3)  # out of quota: run_main.sh stops this lane until the next day


if __name__ == "__main__":
    main()
