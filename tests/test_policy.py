import json
import os
import tempfile
import unittest

from policy import ReusePolicy, doc_status, norm_code, norm_frame, norm_series

BODY = ("Hi, I'm using SyncVault 4.2.7 on Windows 11. Whenever I open the app since the weekend "
        "the app shows the error. The scheduled backup overlaps with my morning login time. "
        "Waiting ten minutes and opening it again makes it work. What I tried so far: restarting.")


def ticket(key, rid=None, **over):
    r = {"product": "SyncVault", "error_code": "E-1211", "platform": "windows",
         "subject": "E-1211: database locked on Windows", "body": BODY}
    r.update(over)
    if rid:
        r.update(hid=key, resolution_id=rid)
    else:
        r.update(tid=key, seq=1)
    return r


class NormTest(unittest.TestCase):
    def test_norms(self):
        self.assertEqual(norm_code("E-1042"), norm_code("e1042"))
        self.assertEqual(norm_frame("lattice/net/http.py::fetch"), norm_frame("lattice.net.http.fetch"))
        self.assertEqual(norm_series("v3.1.4"), "3.1")
        self.assertEqual(doc_status("The change is authorised by the board"), "approved")
        self.assertEqual(doc_status("Release notes only"), "none")


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        with open(os.path.join(self.dir, "history.jsonl"), "w") as handle:
            handle.write(json.dumps(ticket("H-1", "R-01")) + "\n")

    def test_duplicate_reused(self):
        answer, reason = ReusePolicy("tickets", self.dir).decide(ticket("T-1", error_code="e1211"))
        self.assertEqual(answer, {"resolution_id": "R-01"})
        self.assertTrue(reason["reused"])

    def test_platform_flip_blocked_by_gate(self):
        answer, reason = ReusePolicy("tickets", self.dir).decide(ticket("T-1", platform="android"))
        self.assertIsNone(answer)
        self.assertEqual(reason["blocked"]["key"], "H-1")
        # without the gate, the same near-twin would be (wrongly) reused
        answer, _ = ReusePolicy("tickets", self.dir, use_gate=False).decide(ticket("T-1", platform="android"))
        self.assertIsNotNone(answer)

    def test_cue_flip_blocked_by_threshold(self):
        body = BODY.replace("The scheduled backup overlaps with my morning login time. "
                            "Waiting ten minutes and opening it again makes it work.",
                            "A second copy of the app was running in another window. "
                            "Closing it fixed the issue for a while.")
        answer, _ = ReusePolicy("tickets", self.dir).decide(ticket("T-1", body=body))
        self.assertIsNone(answer)

    def test_verified_task_is_indexed(self):
        policy = ReusePolicy("tickets", self.dir)
        other = dict(product="Tallyboard", error_code="E-6266", platform="android")
        self.assertIsNone(policy.decide(ticket("T-2", **other))[0])
        policy.add(ticket("T-1", **other), {"resolution_id": "R-03"})
        self.assertEqual(policy.decide(ticket("T-2", **other))[0], {"resolution_id": "R-03"})


if __name__ == "__main__":
    unittest.main()
