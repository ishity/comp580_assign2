"""MinHash signatures over word 3-shingles, and a banded LSH index.

Design:
  * Text is normalised (lower-case, punctuation dropped, whitespace collapsed)
    and split into word 3-shingles; a text of fewer than three words is one
    shingle. ``mask_numbers`` collapses digit runs to "0" so that two log files
    that differ only in timestamps look alike (used by content reuse only; for
    task identity digits matter, E-1042 is not E-1043).
  * Each shingle is mapped to a 64-bit integer with blake2b, then hashed by 128
    universal hash functions h_i(x) = (a_i * x + b_i) mod p with p = 2^61 - 1
    and (a_i, b_i) drawn from ``random.Random(seed)``. Component i of the
    signature is min over shingles of h_i. The fraction of equal components is
    an unbiased estimate of Jaccard similarity.
  * LSH splits the 128 components into b bands of r rows. Two items become
    candidates when any band matches; the S-curve midpoint is about (1/b)^(1/r).
    The default 32 x 4 gives 0.42; policy.py uses 64 x 2 (0.13) where its
    threshold is 0. Retrieval is deliberately wide: the final decision is made
    by the caller (policy.py), not by the index.
"""

import hashlib
import random
import re

NUM_PERM = 128
PRIME = (1 << 61) - 1
SHINGLE_SIZE = 3


def tokens(text, mask_numbers=False):
    """Normalised word tokens: lower-case alphanumeric runs."""
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    if mask_numbers:
        words = [re.sub(r"\d+", "0", w) for w in words]
    return words


def shingles(text, k=SHINGLE_SIZE, mask_numbers=False):
    """Set of word k-shingles; short texts become a single shingle."""
    words = tokens(text, mask_numbers)
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a, b):
    """Exact Jaccard similarity of two sets (used by tests and diagnostics)."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _hash64(shingle):
    return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big")


class MinHasher:
    """128 fixed hash functions; ``signature(set)`` returns a tuple of minima."""

    def __init__(self, num_perm=NUM_PERM, seed=0):
        rng = random.Random(seed)
        self.params = [(rng.randrange(1, PRIME), rng.randrange(0, PRIME)) for _ in range(num_perm)]

    def signature(self, shingle_set):
        xs = [_hash64(s) for s in shingle_set] or [0]
        return tuple(min((a * x + b) % PRIME for x in xs) for a, b in self.params)

    def text_signature(self, text, mask_numbers=False):
        return self.signature(shingles(text, mask_numbers=mask_numbers))


def estimate_jaccard(sig_a, sig_b):
    """Fraction of signature components that agree."""
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


class LSHIndex:
    """Banded LSH: ``bands`` x ``rows`` must equal the signature length."""

    def __init__(self, bands=32, rows=4):
        self.bands, self.rows = bands, rows
        self.buckets = [dict() for _ in range(bands)]
        self.signatures = {}

    def _band_keys(self, sig):
        assert len(sig) == self.bands * self.rows, "signature length must be bands * rows"
        return [sig[i * self.rows:(i + 1) * self.rows] for i in range(self.bands)]

    def add(self, key, sig):
        self.signatures[key] = sig
        for bucket, band in zip(self.buckets, self._band_keys(sig)):
            bucket.setdefault(band, []).append(key)

    def query(self, sig):
        """Keys sharing at least one band with ``sig`` (insertion order)."""
        found = {}
        for bucket, band in zip(self.buckets, self._band_keys(sig)):
            for key in bucket.get(band, ()):
                found[key] = None
        return list(found)

    def __len__(self):
        return len(self.signatures)
