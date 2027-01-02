import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pool


def write_run(root: Path, name: str, raw_rows, ref_rows=None):
    run = root / name
    raw_dir = run / "eval" / "run" / "raw"
    raw_dir.mkdir(parents=True)
    if ref_rows is None:
        ref_rows = [{"pdb_id": "t1", "seed": "1", "sample": "0", "ranking_score": "0.9"}]
    with open(run / "eval" / "run" / "prediction_reference.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=["pdb_id", "seed", "sample", "ranking_score"])
        w.writeheader()
        w.writerows(ref_rows)
    with open(raw_dir / "interface_protein_protein_ost.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=["pdb_id", "seed", "sample", "interface_chain_id_1", "interface_chain_id_2", "dockq_score"])
        w.writeheader()
        w.writerows(raw_rows)
    (run / "run.json").write_text(json.dumps({"targets": ["t1"], "seeds": ["1"]}), encoding="utf-8")
    return str(run)


class PoolTopValidationTests(unittest.TestCase):
    def test_valid_vs_missing_or_invalid_duplicate_rows_raise_in_either_order(self):
        for bad in ("", "   ", "NA", "nan", "inf", "-inf", "-0.1", "1.5"):
            for order in (
                [
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": "0.8"},
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": bad},
                ],
                [
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": bad},
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": "0.8"},
                ],
            ):
                with tempfile.TemporaryDirectory() as td:
                    run = write_run(Path(td), "r1", order)
                    with self.assertRaisesRegex(ValueError, "conflicting DockQ"):
                        pool.top(run)

    def test_whitespace_or_non_numeric_single_row_is_unscored_and_identical_dups_allowed(self):
        for bad in ("", "   ", "NA", "nan", "-0.1", "1.5"):
            with tempfile.TemporaryDirectory() as td:
                rows = [
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": bad},
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": bad},
                ]
                run = write_run(Path(td), "r1", rows)
                with mock.patch("builtins.print"):
                    self.assertEqual(pool.top(run), {})
        with tempfile.TemporaryDirectory() as td:
            rows = [
                {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": "0.0"},
                {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": "0.0"},
                {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "C", "dockq_score": "1.0"},
            ]
            run = write_run(Path(td), "r1", rows)
            self.assertEqual(pool.top(run), {("t1", "A", "B"): 0.0, ("t1", "A", "C"): 1.0})


class CheckedPairsValidationTests(unittest.TestCase):
    def test_rejects_empty_run_paths_and_malformed_specs(self):
        with tempfile.TemporaryDirectory() as td:
            r1 = write_run(Path(td), "r1", [])
            for bad_spec in (f"{r1},:{r1},{r1}", f",{r1}:{r1},{r1}", f"{r1}:{r1},", f":{r1}", f"{r1}:", f"{r1}:   "):
                with self.assertRaises(SystemExit) as ctx:
                    pool.checked_pairs([bad_spec], same_count=False)
                self.assertIn("empty run path", str(ctx.exception))
            for malformed in (r1, f"{r1}:{r1}:{r1}"):
                with self.assertRaises(SystemExit) as ctx:
                    pool.checked_pairs([malformed])
                self.assertIn("expected reference:mode", str(ctx.exception))
            # Control: valid pair passes cleanly
            res = pool.checked_pairs([f"{r1}:{r1}"])
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0][1], [r1])
            self.assertEqual(res[0][2], [r1])


if __name__ == "__main__":
    unittest.main(verbosity=2)


class SameTargetsRunJsonTests(unittest.TestCase):
    """A missing or unreadable run.json must not be reported as an empty targets list:
    the old message sent the reader to edit a file that was not there."""

    def _targets(self, run):
        return pool.same_targets([run], None)

    def test_missing_run_json_says_so_and_points_at_the_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "runs" / "r1").mkdir(parents=True)
            (root / "runs" / "r1" / "run.json").write_text(
                json.dumps({"targets": ["t1"]}), encoding="utf-8")
            cwd = os.getcwd()
            try:
                os.chdir(root)          # the hint looks for runs/<name> under the cwd
                with self.assertRaises(SystemExit) as e:
                    self._targets("r1")
            finally:
                os.chdir(cwd)
            msg = str(e.exception)
            self.assertIn("no such file", msg)
            self.assertIn("runs/r1", msg)           # names the run that does exist
            self.assertNotIn("targets list", msg)   # not the empty-list message

    def test_unparsable_run_json_is_named_as_json_not_as_missing_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "r2"
            run.mkdir()
            (run / "run.json").write_text("{\"targets\": [\"t1\"", encoding="utf-8")
            with self.assertRaises(SystemExit) as e:
                self._targets(str(run))
            msg = str(e.exception)
            self.assertIn("not valid JSON", msg)
            self.assertNotIn("targets list", msg)

    def test_empty_targets_list_still_gets_the_original_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "r3"
            run.mkdir()
            (run / "run.json").write_text(json.dumps({"targets": []}), encoding="utf-8")
            with self.assertRaises(SystemExit) as e:
                self._targets(str(run))
            self.assertIn("nonempty targets list", str(e.exception))

    def test_a_good_run_json_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "r4"
            run.mkdir()
            (run / "run.json").write_text(json.dumps({"targets": ["t1", "t2"]}), encoding="utf-8")
            self.assertEqual(self._targets(str(run)), {"t1", "t2"})
