import unittest

from content import ContentReuser, apply_diff, make_diff


def numbered(lines):
    return "\n".join("%d\t%s" % (i, line) for i, line in enumerate(lines, 1))


BASE = ["[system]", "hostname = web-01", "kernel = 5.15.0-105-generic"] + \
       ["pkg%02d = 1.%d.0" % (i, i) for i in range(40)] + ["[mounts]", "/ /dev/sda1 ext4 size_gb=80 used_pct=41"]


class DiffTest(unittest.TestCase):
    def test_roundtrip_with_insert_delete_replace(self):
        new = list(BASE)
        new[2] = "kernel = 5.15.0-107-generic"
        del new[10]
        new.insert(20, "extra = 1")
        a, b = numbered(BASE), numbered(new)
        hunks, is_numbered = make_diff(a, b)
        self.assertTrue(is_numbered)
        self.assertEqual(apply_diff(a, hunks, is_numbered), b)
        # an insertion does not drag every later line into the diff
        self.assertLessEqual(len([h for h in hunks if h.startswith("@@")]), 3)

    def test_roundtrip_plain(self):
        a = "\n".join(BASE)
        b = a.replace("used_pct=41", "used_pct=93")
        hunks, is_numbered = make_diff(a, b)
        self.assertFalse(is_numbered)
        self.assertEqual(apply_diff(a, hunks, False), b)


class ReuserTest(unittest.TestCase):
    def test_near_duplicate_is_folded_and_keeps_changed_values(self):
        r = ContentReuser()
        first = numbered(BASE)
        changed = list(BASE)
        changed[1] = "hostname = web-02"
        changed[-1] = "/ /dev/sda1 ext4 size_gb=80 used_pct=93"
        second = numbered(changed)
        self.assertEqual(r.process("read_file(a.txt)", first), first)
        out = r.process("read_file(b.txt)", second)
        self.assertTrue(out.startswith("[reuse] read_file(b.txt) is the same as read_file(a.txt)"))
        for value in ("web-02", "used_pct=93", "web-01", "used_pct=41"):
            self.assertIn(value, out)
        self.assertLess(len(out), 0.7 * len(second))
        self.assertEqual(r.stats["diffed"], 1)

    def test_identical_output_is_one_line(self):
        r = ContentReuser()
        text = numbered(BASE)
        r.process("read_file(a.txt)", text)
        self.assertEqual(r.process("bash(cat a.txt)", text),
                         "[reuse] bash(cat a.txt) is identical to read_file(a.txt).")

    def test_low_savings_returns_original(self):
        r = ContentReuser()
        a = "\n".join("2026-01-01T00:00:%02dZ host-01 INFO health check ok" % i for i in range(40))
        b = "\n".join("2026-01-01T00:01:%02dZ host-02 INFO health check ok" % i for i in range(40))
        r.process("read_file(a.log)", a)
        self.assertEqual(r.process("read_file(b.log)", b), b)
        self.assertEqual(r.stats["low_savings"], 1)

    def test_short_and_error_outputs_untouched(self):
        r = ContentReuser()
        r.process("x", "short")
        self.assertEqual(r.process("y", "short"), "short")
        err = "ERROR: " + "x" * 500
        r.process("a", err)
        self.assertEqual(r.process("b", err), err)

    def test_unrelated_output_untouched(self):
        r = ContentReuser()
        r.process("a", numbered(BASE))
        other = "\n".join("totally different line %d with words" % i for i in range(30))
        self.assertEqual(r.process("b", other), other)

    def test_never_references_a_folded_output(self):
        r = ContentReuser()
        a = numbered(BASE)
        b = a.replace("web-01", "web-02")
        c = a.replace("web-01", "web-03")
        r.process("A", a)
        r.process("B", b)
        self.assertIn("same as A", r.process("C", c))

    def test_wrap_keeps_name_and_spec(self):
        class Tool:
            def __init__(self, name, spec, run):
                self.name, self.spec, self.run = name, spec, run
        text = numbered(BASE)
        tools = [Tool("read_file", {"s": 1}, lambda path: text), Tool("write_file", {}, lambda path, content: "")]
        r = ContentReuser()
        wrapped = r.wrap(tools)
        self.assertEqual([t.name for t in wrapped], ["read_file"])
        self.assertEqual(wrapped[0].spec, {"s": 1})
        wrapped[0].run(path="a")
        self.assertEqual(wrapped[0].run(path="a"), "[reuse] read_file(a) is identical to read_file(a).")

    def test_identical_never_longer_than_output(self):
        reuser = ContentReuser()
        out = "x" * 250
        long_call = "bash(" + "echo hi; " * 100 + ")"
        reuser.process("bash(a)", out)
        shown = reuser.process(long_call, out)
        self.assertLessEqual(len(shown), len(out))
        self.assertEqual(reuser.stats["chars_in"] - reuser.stats["chars_out"] >= 0, True)


if __name__ == "__main__":
    unittest.main()
