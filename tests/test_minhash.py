import math
import random
import unittest

from minhash import LSHIndex, MinHasher, estimate_jaccard, jaccard, shingles


class ShingleTest(unittest.TestCase):
    def test_normalisation(self):
        self.assertEqual(shingles("The  Quick, brown FOX!"), {"the quick brown", "quick brown fox"})

    def test_short_text_is_one_shingle(self):
        self.assertEqual(shingles("Hello world"), {"hello world"})

    def test_mask_numbers(self):
        self.assertEqual(shingles("at 12:30 ok", mask_numbers=True), shingles("at 09:15 ok", mask_numbers=True))
        self.assertNotEqual(shingles("at 12:30 ok"), shingles("at 09:15 ok"))


class MinHashTest(unittest.TestCase):
    def test_deterministic(self):
        a, b = MinHasher(seed=3), MinHasher(seed=3)
        self.assertEqual(a.text_signature("one two three four"), b.text_signature("one two three four"))
        self.assertEqual(len(a.text_signature("x")), 128)

    def test_estimate_within_standard_error(self):
        rng = random.Random(0)
        hasher = MinHasher(seed=0)
        for target in (0.1, 0.3, 0.5, 0.7, 0.9):
            universe = ["s%d" % i for i in range(2000)]
            rng.shuffle(universe)
            union = 600
            inter = int(round(target * union))
            shared = universe[:inter]
            only = universe[inter:union]
            a = set(shared + only[: (union - inter) // 2])
            b = set(shared + only[(union - inter) // 2:])
            exact = jaccard(a, b)
            est = estimate_jaccard(hasher.signature(a), hasher.signature(b))
            se = math.sqrt(exact * (1 - exact) / 128)
            self.assertLessEqual(abs(est - exact), 3 * se + 1e-9, (target, exact, est))

    def test_identical_and_disjoint(self):
        hasher = MinHasher()
        sig = hasher.signature({"a b c", "b c d"})
        self.assertEqual(estimate_jaccard(sig, sig), 1.0)
        other = hasher.signature({"x y z%d" % i for i in range(50)})
        self.assertLess(estimate_jaccard(sig, other), 0.05)


class LSHTest(unittest.TestCase):
    def test_retrieves_near_duplicate_not_unrelated(self):
        hasher, index = MinHasher(), LSHIndex(32, 4)
        base = " ".join("word%d" % i for i in range(200))
        near = base.replace("word50", "changed")
        other = " ".join("other%d" % i for i in range(200))
        index.add("base", hasher.text_signature(base))
        index.add("other", hasher.text_signature(other))
        self.assertEqual(index.query(hasher.text_signature(near)), ["base"])

    def test_band_shape_checked(self):
        with self.assertRaises(AssertionError):
            LSHIndex(32, 4).add("k", (1, 2, 3))


if __name__ == "__main__":
    unittest.main()
