"""Task-level reuse: answer an incoming task from a verified one, or decline.

A reuse decision has three stages, and similarity is only the last of them:

  1. Retrieve. Every verified item (history records, plus incoming tasks whose
     answers passed the verifier) is indexed by the MinHash signature of its
     free text; banded LSH returns candidates for the incoming task.
  2. Gate. A candidate survives only if the dataset's visible identity fields
     (the "When a previous answer is safe to reuse" rule of each dataset
     README) are equal after normalisation. Hard negatives are near-twins with
     one answer-deciding slot flipped, and most flips land in these fields.
  3. Threshold. Among gated candidates the one with the highest estimated
     Jaccard is reused if it reaches ``tau``. Where the fields fully decide the
     answer (docs, citations, corpus datasets) tau is 0: any gated LSH
     candidate is safe, and MinHash only finds the candidates. Where a free-text cue also decides it (tickets, bugs) tau must sit
     above the hard-negative band (about 0.5) and below cosmetic duplicates.

Similarity alone is never enough: a docs memo whose status flips from
"approved" to "rejected" keeps ~90% of its shingles, and a hosts request about
another fleet reads the same word for word. Reused answers are not added back
to the index, so one wrong reuse cannot seed another.
"""

import json
import os
import re

from minhash import LSHIndex, MinHasher, estimate_jaccard


def norm_text(value):
    return " ".join(re.findall(r"[a-z0-9]+", str(value or "").lower()))


def norm_code(value):
    """E-1042, e1042, 'E 1042' -> 'e1042'; FLT-1646 and FLT1646 likewise."""
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def norm_frame(frame):
    """lattice/net/http.py::fetch:12 and lattice.net.http.fetch are one frame."""
    frame = str(frame).strip().lower()
    frame = re.sub(r":\d+$", "", frame)
    frame = re.sub(r"\.py::", ".", frame)
    return frame.replace("/", ".").replace("::", ".")


def norm_series(version):
    """3.1.2, v3.1.4 and '3.1.0 (build 7)' are all series 3.1."""
    match = re.search(r"(\d+)\.(\d+)", str(version))
    return "%s.%s" % match.groups() if match else norm_text(version)


def norm_doi(doi):
    doi = str(doi or "").strip().lower()
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", doi)
    return re.sub(r"^doi:\s*", "", doi).rstrip(". ")


def norm_author(name):
    """'Priya Nair', 'Nair, P.' and 'P. Nair' -> ('nair', 'p')."""
    name = str(name).strip()
    if "," in name:
        surname, given = [p.strip() for p in name.split(",", 1)]
    else:
        parts = name.split()
        surname, given = (parts[-1], " ".join(parts[:-1])) if len(parts) > 1 else (name, "")
    return norm_text(surname), norm_text(given)[:1]


# docs: identifier in the title; status class = first class whose stem occurs (scan order matters).
DOC_IDENT = re.compile(r"\b(CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.IGNORECASE)
DOC_STEMS = [("approved", ("approv", "authoris")), ("rejected", ("reject", "declin")),
             ("request", ("request", "pending")), ("resolved", ("resolv", "closed")),
             ("open", ("ongoing", "under investigation")), ("final", ("effective", "in force")),
             ("draft", ("draft", "for comment"))]


def doc_status(text):
    text = norm_text(text)
    return next((name for name, stems in DOC_STEMS if any(s in text for s in stems)), "none")


def doc_gate(r, _):
    match = DOC_IDENT.search(r.get("title", ""))
    return (match.group(0).upper() if match else None,
            doc_status(r.get("title", "") + " " + r.get("body", "")))


def citation_gate(r, venues):
    c = r["citation"]
    venue = norm_text(c.get("venue"))
    return (norm_doi(c.get("doi")), norm_text(c.get("title")),
            tuple(norm_author(a) for a in c.get("authors", [])),
            venues.get(venue, venue), str(c.get("year")))


def citation_text(r):
    """The structured citation, not ``raw``: the print style carries no information."""
    c = r["citation"]
    return " ".join([" ".join(c.get("authors", [])), c.get("title", ""), c.get("venue", ""),
                     str(c.get("year", "")), c.get("doi", "")])


def corpus_gate(r, _):
    return norm_code(r["scenario"]), norm_text(r["kind"]), norm_code(r.get("target"))


def corpus_text(r):
    return r["subject"] + "\n" + r["body"]


CORPUS = dict(text=corpus_text, gate=corpus_gate, fields=("scenario", "kind", "target"),
              answer=lambda r: r["answer"], tau=0.0, bands=64)

# Per dataset: the text to shingle, the identity gate (and its field names, for
# the log), how a history record's answer maps to answer.json, the similarity
# threshold, and the LSH banding. The banding follows the threshold: with tau 0
# the gate is the decision, so retrieval should be as wide as is cheap
# (64 bands x 2 rows, S-curve midpoint ~0.13, finds paraphrases at J ~0.2);
# with tau 0.6, 32 x 4 (midpoint ~0.42) already retrieves J >= 0.6 with
# probability > 0.99 and returns far fewer candidates.
DATASETS = {
    "tickets": dict(
        text=lambda r: r["subject"] + "\n" + r["body"],
        gate=lambda r, _: (norm_text(r["product"]), norm_code(r["error_code"]), norm_text(r["platform"])),
        fields=("product", "error_code", "platform"),
        answer=lambda r: {"resolution_id": r["resolution_id"]},
        tau=0.6, bands=32),
    "bugs": dict(
        text=lambda r: r["title"] + "\n" + r["body"] + "\n" + r["stacktrace"],
        gate=lambda r, _: (str(r["exception"]).split(".")[-1].lower(), norm_frame(r["top_frame"]),
                           norm_series(r["version"])),
        fields=("exception", "top_frame", "series"),
        answer=lambda r: {"component": r["component"], "root_cause": r["root_cause"]},
        tau=0.6, bands=32),
    "docs": dict(
        text=lambda r: r["title"] + "\n" + r["body"],
        gate=doc_gate, fields=("identifier", "status_class"),
        answer=lambda r: {"category": r["category"], "duplicate_of": r["hid"]},
        tau=0.0, bands=64),
    "citations": dict(
        text=citation_text, gate=citation_gate, fields=("doi", "title", "authors", "venue", "year"),
        answer=lambda r: r["verdict"], tau=0.0, bands=64),
    **{name: CORPUS for name in ("hosts", "configs", "code", "logs", "threads", "revisions")},
}


def venue_aliases(env_dir):
    """Every venue name or abbreviation in db.json -> its first abbreviation."""
    path = os.path.join(env_dir, "db.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        venues = json.load(handle).get("venues", [])
    return {norm_text(alias): norm_text(v["abbrev"][0])
            for v in venues for alias in [v["name"]] + list(v["abbrev"])}


class ReusePolicy:
    """Index of verified items for one dataset; ``decide(task)`` -> (answer | None, reason)."""

    def __init__(self, dataset, env_dir, tau=None, use_gate=True, seed=0, bands=None):
        self.spec = DATASETS[dataset]
        self.tau = self.spec["tau"] if tau is None else tau
        self.use_gate = use_gate
        self.venues = venue_aliases(env_dir)
        self.hasher = MinHasher(seed=seed)
        bands = bands or self.spec["bands"]
        self.index = LSHIndex(bands=bands, rows=len(self.hasher.params) // bands)
        self.items = {}  # key -> (gate tuple, answer)
        with open(os.path.join(env_dir, "history.jsonl"), encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    self._add(record["hid"], record, self.spec["answer"](record))

    def _add(self, key, record, answer):
        self.items[key] = (self.spec["gate"](record, self.venues), answer)
        self.index.add(key, self.hasher.text_signature(self.spec["text"](record)))

    def add(self, task, answer):
        """Index a task whose answer passed the verifier (never a reused answer)."""
        self._add(task["tid"], task, answer)

    def decide(self, task):
        sig = self.hasher.text_signature(self.spec["text"](task))
        gate = self.spec["gate"](task, self.venues)
        scored = sorted(((estimate_jaccard(sig, self.index.signatures[k]), k)
                         for k in self.index.query(sig)), reverse=True)
        passed = [(j, k) for j, k in scored if not self.use_gate or self.items[k][0] == gate]
        reason = {"candidates": len(scored), "gated": len(passed), "tau": self.tau}
        blocked = next(((j, k) for j, k in scored if self.items[k][0] != gate), None)
        if blocked:  # the most similar candidate the gate rejected: a hard-negative witness
            theirs = self.items[blocked[1]][0]
            reason["blocked"] = {"key": blocked[1], "jaccard": round(blocked[0], 3), "differs": {
                name: [str(a), str(b)] for name, a, b in zip(self.spec["fields"], gate, theirs) if a != b}}
        if passed:
            reason["best"] = {"key": passed[0][1], "jaccard": round(passed[0][0], 3)}
        if passed and passed[0][0] >= self.tau:
            reason["reused"] = True
            return dict(self.items[passed[0][1]][1]), reason
        reason["reused"] = False
        return None, reason
