"""Regression tests for CLI, CSV, metadata, and screen-report edge cases."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

import numpy as np

if __package__:
    from . import compare, distogram as dg, interchain as ic, screen_summary as screen
else:
    import compare
    import distogram as dg
    import interchain as ic
    import screen_summary as screen


def _cif(name, rows, trailer="\n#\n"):
    return (f"data_{name}\n#\nloop_\n"
            "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_asym_id\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "_atom_site.pdbx_PDB_model_num\n" + rows + trailer).encode()


class InterchainHardeningTests(unittest.TestCase):
    def test_case_insensitive_cif_terminators(self):
        rows = "ATOM CA A 0 0 0 1\nATOM P B 2.5 0 0 1"
        for trailer in ("\nLOOP_\n_other.col\n1\n", "\nDATA_next\n", "\nSTOP_\n", "\nSAVE_frame\n", "\nGLOBAL_\n"):
            with self.subTest(trailer=trailer.strip()):
                self.assertTrue(ic.under_three(_cif("x", rows, trailer)))
        # Standalone keywords loop_/stop_/global_ must not truncate data tokens like loop_1.
        cif_loop_tok = (
            "data_x\nloop_\n_atom_site.label_asym_id\n_atom_site.group_PDB\n_atom_site.label_atom_id\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "loop_1 ATOM CA 0 0 0\nB ATOM P 2.0 0 0\n"
        )
        self.assertEqual(len(list(ic.atom_rows(cif_loop_tok))), 2)
        self.assertTrue(ic.under_three(cif_loop_tok.encode()))

    def test_duplicate_run_json_rejected_even_when_first_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            tgz = Path(tmp) / "dup_empty_runjson.tgz"
            cif = _cif("abc", "ATOM CA A 0 0 0 1\nATOM P B 2.5 0 0 1")
            with tarfile.open(tgz, "w:gz") as tf:
                for name, data in (
                    ("a/run.json", b"{}"),
                    ("b/run.json", b'{"seeds": "7"}'),
                    ("a/pred/abc/abc.cif", cif),
                ):
                    ti = tarfile.TarInfo(name)
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
            with self.assertRaisesRegex(ValueError, "expected one run per input"):
                ic.load_run(tgz)

    def test_one_seed_validates_run_json_types(self):
        self.assertEqual(ic.one_seed({"settings": None, "extra": None, "seeds": "7"}, None), 7)
        for meta in (
            {"settings": 123},
            {"extra": "--seed=7"},
            {"extra": [7]},
            {"seeds": True},
            {"seeds": [False]},
            {"settings": "--seed='unterminated"},
        ):
            with self.subTest(meta=meta):
                with self.assertRaises(ValueError):
                    ic.one_seed(meta, None)

    def test_status_csv_resumed_last_row_wins_and_rejects_malformed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            pred = root / "pred" / "abc"
            pred.mkdir(parents=True)
            (pred / "abc.cif").write_bytes(_cif("abc", "ATOM CA A 0 0 0 1\nATOM P B 2.5 0 0 1"))
            (root / "run.json").write_text(json.dumps({"targets": ["abc"], "seeds": "42"}))

            # Earlier failed attempt followed by later successful retry must keep the target.
            (root / "status.csv").write_text("pdb_id,exit\nabc,1\nabc,0\n")
            self.assertEqual(ic.load_run(root), {("abc", 42, 0): (True, True)})

            # Earlier success followed by later failure must exclude the target.
            (root / "status.csv").write_text("pdb_id,exit\nabc,0\nabc,timeout\n")
            with self.assertRaisesRegex(ValueError, "no predictions"):
                ic.load_run(root)

            # Truncated / malformed status.csv must fail explicitly rather than crash with TypeError.
            for bad in ("", "wrong_col,exit\nabc,0\n", "pdb_id,exit\nabc\n", "pdb_id,exit\nabc,0,extra\n", "pdb_id,exit\n  ,0\n"):
                with self.subTest(bad=bad):
                    (root / "status.csv").write_text(bad)
                    with self.assertRaisesRegex(ValueError, "malformed status.csv"):
                        ic.load_run(root)

    def test_non_object_run_json_raises_clean_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            pred = root / "pred" / "abc"
            pred.mkdir(parents=True)
            (pred / "abc.cif").write_bytes(_cif("abc", "ATOM CA A 0 0 0 1\nATOM P B 4.0 0 0 1"))
            for payload in ("[]", "null", "42", '"text"'):
                with self.subTest(payload=payload):
                    (root / "run.json").write_text(payload)
                    with self.assertRaisesRegex(ValueError, "JSON object"):
                        ic.load_run(root)
                    with contextlib.redirect_stderr(io.StringIO()) as err:
                        with self.assertRaises(SystemExit) as cm:
                            ic.main([str(root)])
                    self.assertEqual(cm.exception.code, 2)
                    self.assertIn("JSON object", err.getvalue())

    def test_load_csv_rejects_truncated_extra_and_blank_rows(self):
        header = "run,pdb_id,seed,sample,top,under_3A\n"
        bad_rows = [
            "r1,abc,1,0,1\n",          # truncated row (missing under_3A)
            "r1,abc,1,0,1,0,extra\n",  # extra column
            "   ,abc,1,0,1,0\n",       # whitespace-only run
            "r1,  ,1,0,1,0\n",         # whitespace-only pdb_id
        ]
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "bad.csv"
            for row in bad_rows:
                with self.subTest(row=row.strip()):
                    csv_path.write_text(header + row)
                    with self.assertRaises(ValueError):
                        ic.load_csv(str(csv_path))


class DistogramCliHardeningTests(unittest.TestCase):
    def test_rejects_empty_commands_unmatched_quotes_and_whitespace_targets(self):
        cases = [
            (["--data=d", "--ref=", "--arm=cf-af3"], "needs a command"),
            (["--data=d", "--ref=   ", "--arm=cf-af3"], "needs a command"),
            (["--data=d", "--ref=cf-af3", "--arm=   "], "needs a command"),
            (["--data=d", "--ref=cf-af3 'unclosed", "--arm=cf-af3"], "invalid --ref"),
            (["--data=d", "--ref=cf-af3", "--arm=cf-af3 \"unclosed"], "invalid --arm"),
            (["--data=d", "--ref=cf-af3", "--arm=cf-af3", "--settings=--recycles='10"], "invalid --settings"),
            (["--data=d", "--ref=cf-af3", "--arm=cf-af3", "--targets=7yf2,bad target"], "whitespace"),
        ]
        for argv, msg in cases:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as cm:
                    dg.main(argv)
                self.assertEqual(cm.exception.code, 2)
                self.assertIn(msg, err.getvalue())


class CompareIntervalHardeningTests(unittest.TestCase):
    def test_interval_rejects_empty_zero_weight_and_nonfinite_rows(self):
        rng = np.random.default_rng(0)
        for bad, pattern in (
            (np.zeros((0, 2)), "non-empty"),
            (np.zeros((3, 2)), "positive-weight"),
            (np.array([[1.0, np.nan], [1.0, 0.0]]), "non-finite"),
            (np.array([[np.inf, 0.0]]), "non-finite"),
        ):
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ValueError, pattern):
                    compare.interval(bad, rng)


class ScreenSummaryHardeningTests(unittest.TestCase):
    def test_monomer_only_and_empty_screen_write_valid_csv_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            screen.write_screen(tmp, [], {}, {}, {}, {}, {}, set(), {"monomer_protein": 5})
            with (Path(tmp) / "samples.csv").open(newline="") as f:
                r = csv.DictReader(f)
                self.assertEqual(r.fieldnames, screen.SAMPLE_FIELDS)
                self.assertEqual(list(r), [])
            with (Path(tmp) / "screen.csv").open(newline="") as f:
                r = csv.DictReader(f)
                self.assertEqual(r.fieldnames, screen.SUMMARY_FIELDS)
                rows = list(r)
                self.assertEqual(len(rows), 1)
                self.assertEqual((rows[0]["task"], rows[0]["asked"], rows[0]["unavailable"]),
                                 ("monomer_protein", "5", "monomer lDDT"))

        with tempfile.TemporaryDirectory() as tmp:
            screen.write_screen(tmp, [], {}, {}, {}, {}, {}, set(), {})
            with (Path(tmp) / "screen.csv").open(newline="") as f:
                r = csv.DictReader(f)
                self.assertEqual(r.fieldnames, screen.SUMMARY_FIELDS)
                self.assertEqual(list(r), [])

    def test_number_rejects_booleans(self):
        self.assertIsNone(screen.number(True))
        self.assertIsNone(screen.number(False))
        self.assertEqual(screen.number("0.5"), 0.5)

    def test_write_csv_cleans_up_part_on_error_and_rejects_empty_without_fieldnames(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.csv"
            with self.assertRaises(ValueError):
                screen.write_csv(out, [{"unexpected": 1}], fieldnames=["mode"])
            self.assertFalse(out.with_name(out.name + ".part").exists())
            self.assertFalse(out.exists())
            with self.assertRaisesRegex(ValueError, "fieldnames required"):
                screen.write_csv(out, [], fieldnames=None)


if __name__ == "__main__":
    unittest.main()
