import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from promptopt.cli import main
from promptopt.data.tasks import load
from promptopt.io import write_rows


class ExplainTests(TestCase):
    def invoke(self, out, *methods, task_id="test-007"):
        argv = ["promptopt", "explain", "--out", str(out), "--split", "test",
                "--id", task_id, "--methods", *methods]
        with patch("sys.argv", argv), redirect_stdout(StringIO()) as stdout:
            main()
        return stdout.getvalue()

    def test_archive(self):
        report = json.loads(self.invoke("results", "baseline", "reflective"))
        self.assertIn("without spaces", report["query"])
        baseline, reflective = report["methods"].values()
        self.assertEqual(baseline["prompt_id"], "af40dc8befa5")
        self.assertEqual(baseline["answer"], "brook,ant,turtle")
        self.assertEqual(baseline["checks"], dict(format=True, sequence=True, case=True))
        self.assertTrue(baseline["success"])
        self.assertEqual(reflective["prompt_id"], "74d57c46e78b")
        self.assertEqual(reflective["answer"], "brook, ant, turtle")
        self.assertEqual(reflective["checks"], dict(format=False, sequence=True, case=True))
        self.assertFalse(reflective["success"])

    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory()))
        self.log = self.out / "raw" / "evaluation.jsonl"
        task = next(t for t in load("test") if t["id"] == "test-007")
        self.row = dict(split="test", id=task["id"], user=task["query"], method="baseline",
                        prompt_id="abc", answer=" x\r\n ", success=False, error="timeout",
                        checks=dict(format=False, sequence=False, case=False))

    def test_raw_text_and_error(self):
        write_rows(self.log, [dict(self.row, split="train"), self.row])
        before = self.log.read_bytes()
        output = self.invoke(self.out, "baseline")
        self.assertIn(r'" x\r\n "', output)
        self.assertEqual(json.loads(output)["methods"]["baseline"]["error"], "timeout")
        self.assertEqual(self.log.read_bytes(), before)

    def test_invalid_selection(self):
        for message, records, task_id, method in [
            ("Unknown task ID", [], "test-999", "baseline"),
            ("No evaluation for method", [self.row], "test-007", "reflective"),
            ("Duplicate evaluation", [self.row, self.row], "test-007", "baseline"),
            ("Query mismatch", [dict(self.row, user="other")], "test-007", "baseline"),
        ]:
            with self.subTest(message=message):
                write_rows(self.log, records)
                with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as exc:
                    self.invoke(self.out, method, task_id=task_id)
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
