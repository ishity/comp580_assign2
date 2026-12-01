"""Content-level reuse: fold a tool output that repeats an earlier one into a diff.

One ``ContentReuser`` lives for one task. Each read-only tool output is
MinHashed (number-masked shingles, so two files differing in a few values still
look alike) and compared with the outputs this task has already shown in full.
If the best match reaches ``threshold``, the output is replaced by an exact
line diff against that earlier output:

    [reuse] read_file(inventory/web-02.txt) is the same as read_file(inventory/web-01.txt), except these lines:
    @@ -12,1 +12,1 @@
    - 12    kernel = 5.15.0-105-generic
    + 12    kernel = 5.15.0-107-generic

``@@ -a,n +b,m @@`` means: n lines of the earlier output starting at its line a
are replaced by the m lines of this output starting at line b; every other line
is identical. A byte-identical output becomes one line, ``[reuse] ... is
identical to ...``. Line-numbered ``read_file`` output is diffed on the file
content, so an inserted line does not shift every later line into the diff.

Safety: the original output is returned unchanged when it is short or an
error, when no earlier output is similar enough, when the diff saves less than
``1 - max_ratio`` of the characters, or when applying the diff to the earlier
output does not reproduce this output exactly (checked every time). Only
outputs shown in full are ever referenced, so the model never has to resolve a
chain of diffs. Diff lines are whole lines of the output, so every changed
number, identifier and setting appears verbatim. A reference could in
principle point at an output that compaction has summarised away; outputs more
than ``max_distance`` characters back are therefore not referenced (with the
600K-token budget used here no run comes close to compaction).
"""

import difflib
import re
import time

from minhash import MinHasher, estimate_jaccard

WRAPPED = ("read_file", "grep", "bash", "list_files")
NUMBERED = re.compile(r"^(\d+)\t(.*)$")
HUNK = re.compile(r"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@$")


def describe_call(name, args, limit=120):
    """Short label for a call; long arguments (e.g. a bash script) are cut."""
    text = "%s(%s)" % (name, ", ".join(str(v) for v in args.values()))
    return text if len(text) <= limit else text[:limit - 4] + "...)"


def _content_lines(text):
    """(lines to diff, numbered?) -- read_file's 'N<TAB>' prefixes are stripped."""
    lines = text.split("\n")
    matches = [NUMBERED.match(line) for line in lines]
    if all(m and int(m.group(1)) == i for i, m in enumerate(matches, 1)):
        return [m.group(2) for m in matches], True
    return lines, False


def make_diff(earlier, current):
    """Hunks turning ``earlier`` into ``current`` (both texts); [] if identical."""
    old, numbered = _content_lines(earlier)
    new, numbered_new = _content_lines(current)
    if numbered != numbered_new:
        old, new, numbered = earlier.split("\n"), current.split("\n"), False
    show = (lambda n, line: "%d\t%s" % (n, line)) if numbered else (lambda n, line: line)
    out = []
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        out.append("@@ -%d,%d +%d,%d @@" % (i1 + 1, i2 - i1, j1 + 1, j2 - j1))
        out += ["- " + show(n, old[n - 1]) for n in range(i1 + 1, i2 + 1)]
        out += ["+ " + show(n, new[n - 1]) for n in range(j1 + 1, j2 + 1)]
    return out, numbered


def apply_diff(earlier, hunk_lines, numbered):
    """Rebuild the later output from ``earlier`` and the hunks (the self-check)."""
    old = _content_lines(earlier)[0] if numbered else earlier.split("\n")
    result, pos = [], 0
    for line in hunk_lines:
        header = HUNK.match(line)
        if header:
            start, count = int(header.group(1)) - 1, int(header.group(2))
            result += old[pos:start]
            pos = start + count
        elif line.startswith("+ "):
            body = line[2:]
            result.append(NUMBERED.match(body).group(2) if numbered else body)
    result += old[pos:]
    if numbered:
        return "\n".join("%d\t%s" % (n, line) for n, line in enumerate(result, 1))
    return "\n".join(result)


class ContentReuser:
    """Per-task memory of tool outputs; ``process(ref, output)`` returns what the model sees."""

    def __init__(self, threshold=0.8, min_chars=200, max_ratio=0.7,
                 max_distance=1_000_000, seed=0):
        self.threshold, self.min_chars, self.max_ratio = threshold, min_chars, max_ratio
        self.max_distance = max_distance
        self.hasher = MinHasher(seed=seed)
        self.full = []      # (ref, text, signature, position) of outputs shown in full
        self.position = 0   # characters shown to the model so far
        self.stats = {"outputs": 0, "identical": 0, "diffed": 0, "low_savings": 0,
                      "check_failed": 0, "chars_in": 0, "chars_out": 0, "seconds": 0.0}

    def process(self, ref, output):
        start = time.perf_counter()
        shown = self._fold(ref, output)
        self.stats["outputs"] += 1
        self.stats["chars_in"] += len(output)
        self.stats["chars_out"] += len(shown)
        self.position += len(shown)
        self.stats["seconds"] += time.perf_counter() - start
        return shown

    def _fold(self, ref, output):
        if len(output) < self.min_chars or output.startswith(("ERROR", "BLOCKED")):
            return output
        sig = self.hasher.text_signature(output, mask_numbers=True)
        recent = [e for e in self.full if self.position - e[3] <= self.max_distance]
        for earlier_ref, text, _, _ in recent:
            if text == output:
                folded = "[reuse] %s is identical to %s." % (ref, earlier_ref)
                if len(folded) >= self.max_ratio * len(output):
                    self.stats["low_savings"] += 1
                    return output
                self.stats["identical"] += 1
                return folded
        scored = [(estimate_jaccard(sig, e[2]), i) for i, e in enumerate(recent)]
        best = max(scored, default=(0.0, None))
        if best[0] >= self.threshold:
            earlier_ref, text = recent[best[1]][:2]
            hunks, numbered = make_diff(text, output)
            folded = "[reuse] %s is the same as %s, except these lines:\n%s" % (
                ref, earlier_ref, "\n".join(hunks))
            if apply_diff(text, hunks, numbered) != output:
                self.stats["check_failed"] += 1
            elif len(folded) >= self.max_ratio * len(output):
                self.stats["low_savings"] += 1
            else:
                self.stats["diffed"] += 1
                return folded
        self.full.append((ref, output, sig, self.position))
        return output

    def wrap(self, tools):
        """Copies of the read-only tools whose output goes through ``process``.

        ``tools`` are Spartacus ``Tool`` objects (e.g. ``core_tools(workdir)``);
        the copies keep name and schema, so passed as ``extra_tools`` they
        replace the originals without touching the harness.
        """
        def wrapped(tool):
            def run(**args):
                return self.process(describe_call(tool.name, args), str(tool.run(**args)))
            return type(tool)(tool.name, tool.spec, run)
        return [wrapped(t) for t in tools if t.name in WRAPPED]
