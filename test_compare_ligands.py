"""Regression tests for compare.py and ligands.py edge cases."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import compare, foldbench_eval as fb, ligands
else:
    import compare
    import foldbench_eval as fb
    import ligands


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _make_run(root, seed, dockq_rows, ligand_rows, targets=("a",)):
    base = dict(seed=str(seed), sample="0", ranking_score="0.5")
    _write_csv(root / "eval/run/prediction_reference.csv", [dict(pdb_id=t, **base) for t in targets])
    _write_csv(
        root / "eval/run/raw/interface_protein_protein_ost.csv",
        [dict(pdb_id=t, **base, interface_chain_id_1="A", interface_chain_id_2="B", dockq_score=v)
         for t, v in dockq_rows],
    )
    _write_csv(
        root / "eval/run/raw/interface_protein_ligand_ost.csv",
        [dict(pdb_id=t, **base, native_chain_id_1="A", native_chain_id_2="B", ligand_id="(X)",
              rmsd=rmsd, **{"lddt-pli": pli}) for t, rmsd, pli in ligand_rows],
    )
    (root / "run.json").write_text(json.dumps({"targets": list(targets), "seeds": [seed]}))
    (root / "eval/lookup.txt").write_text(fb.LOOKUP)
    return str(root)


class DockQInputTests(unittest.TestCase):
    def test_short_reference_row_cannot_hide_a_loss(self):
        with tempfile.TemporaryDirectory() as path, contextlib.redirect_stdout(io.StringIO()):
            targets = [f"t{i}" for i in range(50)]
            scores = [(t, "0.8") for t in targets]
            ligands = [("t0", "1.0", "0.9")]
            ref = _make_run(Path(path) / "ref", 42, scores, ligands, targets)
            mode = _make_run(Path(path) / "mode", 42, scores[:-1] + [("t49", "0.05")], ligands, targets)
            args = ("pair", [ref], [mode], set(targets))
            self.assertFalse(compare.compare_pair(*args))

            # Drop the final delimiter and score. Treating this like an
            # explicitly blank score would drop the only loss from both limits.
            raw = Path(ref) / "eval/run/raw/interface_protein_protein_ost.csv"
            raw.write_text(raw.read_text().rsplit(",", 1)[0])
            with self.assertRaisesRegex(ValueError, "dockq_score"):
                compare.compare_pair(*args)
            self.assertTrue(compare.compare_pair("subset", [ref], [mode], set(targets[:-1])))


class DifferentSeedsDenominatorTests(unittest.TestCase):
    def test_self_comparison_with_partial_seed_coverage_is_zero_and_passes(self):
        k = ("a", "A", "B")
        side = [{k: 0.8}, {}]
        mean, share, both, judged, extra, missing, rates = compare.rows(
            side, side, lambda v: v >= 0.23, float, True
        )
        self.assertEqual((both, judged, extra, missing), (1, 1, 0, 1))
        self.assertEqual(rates, [50.0, 50.0])
        self.assertAlmostEqual(mean[0][1], 0.0)
        self.assertAlmostEqual(share[0][1], 0.0)

        with tempfile.TemporaryDirectory() as path, contextlib.redirect_stdout(io.StringIO()) as said:
            root = Path(path)
            r1 = _make_run(root / "r1", 1, [("a", "0.8")], [("a", "1.0", "0.9")])
            r2 = _make_run(root / "r2", 2, [("a", "")], [("a", "", "")])
            ok = compare.compare_pair("self", [r1, r2], [r1, r2], {"a"}, different=True)
            self.assertTrue(ok)
            out = said.getvalue()
            self.assertIn("+0.00  95% [+0.00, +0.00]  within", out)

        with tempfile.TemporaryDirectory() as path, contextlib.redirect_stdout(io.StringIO()) as said:
            root = Path(path)
            r1 = _make_run(root / "r1", 1, [("a", "0.8")], [("a", "1.0", "0.9")])
            r2 = _make_run(root / "r2", 2, [("a", "")], [("a", "", "")])
            ligands.compare_pair("self", [r1, r2], [r1, r2], {"a"}, different=True)
            self.assertNotIn("successes gained", said.getvalue())
            out = said.getvalue()
            self.assertIn("success 50.0% in the reference, 50.0% in the mode", out)
            self.assertIn("+0.0  95% [+0.0, +0.0]", out)
            self.assertNotIn("a loss", out)

    def test_higher_mode_coverage_is_positive_delta_in_compare_and_ligands(self):
        k = ("a", "A", "B")
        ref_scores = [{k: 0.8}] + [{} for _ in range(5)]
        mode_scores = [{k: 0.8} for _ in range(4)] + [{} for _ in range(2)]
        _, share, both, judged, extra, missing, rates = compare.rows(
            ref_scores, mode_scores, lambda v: v >= 0.23, float, True
        )
        self.assertEqual((both, judged, extra, missing), (1, 1, 0, 2))
        self.assertAlmostEqual(rates[0], 100.0 / 6.0)
        self.assertAlmostEqual(rates[1], 400.0 / 6.0)
        self.assertAlmostEqual(share[0][1], 50.0)

        with tempfile.TemporaryDirectory() as path, contextlib.redirect_stdout(io.StringIO()) as said:
            root = Path(path)
            refs = [
                _make_run(root / f"r{i}", i, [("a", "0.8" if i == 0 else "")],
                          [("a", "1.0", "0.9") if i == 0 else ("a", "", "")])
                for i in range(6)
            ]
            modes = [
                _make_run(root / f"m{i}", 10 + i, [("a", "0.8" if i < 4 else "")],
                          [("a", "1.0", "0.9") if i < 4 else ("a", "", "")])
                for i in range(6)
            ]
            ligands.compare_pair("ref:mode", refs, modes, {"a"}, different=True)
            out = said.getvalue()
            self.assertIn("success 16.7% in the reference, 66.7% in the mode", out)
            self.assertIn("+50.0  95% [+50.0, +50.0]", out)

    def test_empty_side_does_not_divide_by_zero(self):
        k = ("a", "A", "B")
        _, share, both, judged, extra, missing, rates = compare.rows(
            [{k: 0.8}], [], lambda v: v >= 0.23, float, True
        )
        self.assertEqual((both, judged, extra, missing), (0, 1, 0, 0))
        self.assertEqual(rates, [100.0, 0.0])
        self.assertAlmostEqual(share[0][1], -100.0)

        _, _, both, judged, extra, missing, rates = compare.rows(
            [], [{k: 0.8}], lambda v: v >= 0.23, float, True
        )
        self.assertEqual((both, judged, extra, missing), (0, 0, 1, 0))
        self.assertEqual(rates, [0.0, 0.0])

        _, _, both, judged, extra, missing, rates = compare.rows(
            [], [], lambda v: v >= 0.23, float, True
        )
        self.assertEqual((both, judged, extra, missing), (0, 0, 0, 0))
        self.assertEqual(rates, [0.0, 0.0])


class CompareOptionsTests(unittest.TestCase):
    def test_subset_value_named_different_seeds_is_preserved(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            (root / "--different-seeds").write_text("t1\nt2\n")
            (root / "sub.txt").write_text("t3\n")
            prev = os.getcwd()
            os.chdir(root)
            try:
                self.assertEqual(
                    compare.options(["--subset", "--different-seeds", "a:b"]),
                    (["a:b"], {"t1", "t2"}, False),
                )
                self.assertEqual(
                    compare.options(["--subset=--different-seeds", "a:b"]),
                    (["a:b"], {"t1", "t2"}, False),
                )
                self.assertEqual(
                    compare.options(["--subset", "--different-seeds", "--different-seeds", "a:b"]),
                    (["a:b"], {"t1", "t2"}, True),
                )
                self.assertEqual(
                    compare.options(["--different-seeds", "--subset", "sub.txt", "a:b"]),
                    (["a:b"], {"t3"}, True),
                )
                self.assertEqual(
                    compare.options(["--subset", "sub.txt", "--different-seeds", "a:b"]),
                    (["a:b"], {"t3"}, True),
                )
                self.assertEqual(
                    compare.options(["--subset", "sub.txt", "a:b", "--different-seeds"]),
                    (["a:b"], {"t3"}, True),
                )
                with self.assertRaisesRegex(SystemExit, "--subset needs a file"):
                    compare.options(["--subset"])
            finally:
                os.chdir(prev)


class LigandsTopValidationTests(unittest.TestCase):
    def _setup_run(self, root, ligand_rows):
        run = root / "eval/run"
        (run / "raw").mkdir(parents=True, exist_ok=True)
        (run / "prediction_reference.csv").write_text(
            "pdb_id,seed,sample,ranking_score\na,1,0,1.0\na,1,1,0.5\n"
        )
        header = "pdb_id,native_chain_id_1,native_chain_id_2,ligand_id,seed,sample,rmsd,lddt-pli\n"
        (run / "raw/interface_protein_ligand_ost.csv").write_text(header + "".join(ligand_rows))

    def test_validate_row_width_before_filtering_predictions(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for target in ("a", "b"):
                # Nonwinning sample of a, or b absent from the prediction table.
                self._setup_run(root, [f"{target},A,B,X,1,1,1"])
                for read in (ligands.top, ligands.all_samples):
                    with self.subTest(target=target, reader=read.__name__):
                        with self.assertRaisesRegex(ValueError, "missing lddt-pli"):
                            read(root, {target})
                        self.assertEqual(read(root, {"other"}), {})

    def test_missing_ligand_score_field_is_not_an_explicit_blank(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            valid = "a,A,B,X,1,0,1,0.9\n"
            short = "a,A,C,Y,1,0,1"
            self._setup_run(root, [valid, short])
            for read in (ligands.top, ligands.all_samples):
                with self.assertRaisesRegex(ValueError, r"interface_protein_ligand_ost.csv:3: missing lddt-pli"):
                    read(root)
                self.assertEqual(read(root, {"b"}), {})

            self._setup_run(root, [valid, short + ",\n"])
            for read in (ligands.top, ligands.all_samples):
                self.assertEqual(list(read(root).values()), [(1., .9)])

    def test_mixed_decimal_ids_keep_ligands_paired(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            self._setup_run(root, ["a,A,B,X,75.0,0.0,1,0.9\n", "a,A,B,X,75,1,3,0.8\n"])
            (root / "eval/run/prediction_reference.csv").write_text(
                "pdb_id,seed,sample,ranking_score\na,75,0,1.0\na,75.0,1.0,0.5\n")
            key = ("a", "A", "B", "X")
            self.assertEqual(ligands.top(root), {key: (1., .9)})
            self.assertEqual(ligands.all_samples(root), {key + (75, 0): (1., .9), key + (75, 1): (3., .8)})

    def test_success_changes_before_target_averaging(self):
        with tempfile.TemporaryDirectory() as path:
            a, b = Path(path) / "ref", Path(path) / "mode"
            for folder, values in ((a, (1, 3)), (b, (3, 1))):
                self._setup_run(folder, [f"a,A,B,X,1,{i},{r},0.9\n" for i, r in enumerate(values)])
                (folder / "run.json").write_text(json.dumps({"targets": ["a"], "seeds": [1]}))
            with contextlib.redirect_stdout(io.StringIO()) as said:
                ligands.compare_pair("swap", [str(a)], [str(b)], {"a"}, read=ligands.all_samples)
            self.assertIn("+0.0  95% [+0.0, +0.0]", said.getvalue())
            self.assertIn("successes gained: 1, lost: 1", said.getvalue())
            with contextlib.redirect_stdout(io.StringIO()) as said:
                ligands.compare_pair("same", [str(a)], [str(a)], {"a"})
            self.assertIn("successes gained: 0, lost: 0", said.getvalue())

    def test_small_success_upper_limit_round_trips(self):
        with tempfile.TemporaryDirectory() as path, contextlib.redirect_stdout(io.StringIO()) as said:
            ref = _make_run(Path(path) / "ref", 1, [("a", "0.5")], [("a", 3, 0.9)])
            mode = _make_run(Path(path) / "mode", 1, [("a", "0.5")], [("a", 1, 0.9)])
            def scores(run, wanted):
                return {("a", i): (1 if run == mode and i == 0 else 3, 0.9) for i in range(2001)}
            ligands.compare_pair("small", [ref], [mode], {"a"}, read=scores)
            self.assertIn(f", {100 / 2001:+}]", said.getvalue())

    def test_all_samples_matches_listed_ids_and_resamples_targets(self):
        with tempfile.TemporaryDirectory() as path:
            a, b = Path(path) / "ref", Path(path) / "mode"
            top = "a,A,B,X,1,0,1,0.9\n"
            second = "a,A,B,X,1,1,1,0.9\n"
            self._setup_run(a, [second, top, second])
            self._setup_run(b, [top, "a,A,B,X,1,2,1,0.9\n"])
            self.assertEqual(ligands.top(a), ligands.top(b))
            for run in (a, b):
                (run / "run.json").write_text(json.dumps({"targets": ["a"], "seeds": [1]}))
            cmd = [sys.executable, str(Path(ligands.__file__).resolve()), "--all-samples", "ref:mode"]
            result = subprocess.run(cmd, cwd=path, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("1 of 2 reference ligand samples paired", result.stdout)
            self.assertIn("successes gained: 0, lost: 1", result.stdout)
            self.assertIn("-50.0  95% [-50.0, -50.0]", result.stdout)

            self._setup_run(b, [top, second, "a,A,B,X,1,1,3,0.9\n"])
            with self.assertRaisesRegex(ValueError, "conflicting ligand scores"):
                ligands.all_samples(b)

    def test_rejects_out_of_range_metrics_and_accepts_boundaries(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for rmsd, pli in (("-1.0", "0.9"), ("1.0", "-0.01"), ("1.0", "1.5"), ("nan", "0.9"), ("1.0", "inf")):
                with self.subTest(rmsd=rmsd, pli=pli):
                    self._setup_run(root, [f"a,A,B,X,1,0,{rmsd},{pli}\n"])
                    self.assertEqual(ligands.top(path), {})

            self._setup_run(root, [
                "a,A,B,X0,1,0,0.0,1.0\n",
                "a,A,B,X1,1,0,0.0,0.0\n",
                "a,A,B,X2,1,0,10.5,0.5\n",
            ])
            self.assertEqual(
                ligands.top(path),
                {
                    ("a", "A", "B", "X0"): (0.0, 1.0),
                    ("a", "A", "B", "X1"): (0.0, 0.0),
                    ("a", "A", "B", "X2"): (10.5, 0.5),
                },
            )

    def test_conflicting_valid_vs_invalid_duplicate_rows_raise(self):
        bad_rows = [
            "a,A,B,X,1,0,,\n",
            "a,A,B,X,1,0,,0.9\n",
            "a,A,B,X,1,0,1.0,\n",
            "a,A,B,X,1,0,nan,0.9\n",
            "a,A,B,X,1,0,1.0,nan\n",
            "a,A,B,X,1,0,inf,0.9\n",
            "a,A,B,X,1,0,-inf,0.9\n",
            "a,A,B,X,1,0,-1.0,0.9\n",
            "a,A,B,X,1,0,1.0,1.5\n",
            "a,A,B,X,1,0,1.0,-0.1\n",
        ]
        good = "a,A,B,X,1,0,1.0,0.9\n"
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for bad in bad_rows:
                for order, rows in (("good_then_bad", [good, bad]), ("bad_then_good", [bad, good])):
                    with self.subTest(order=order, bad=bad.strip()):
                        self._setup_run(root, rows)
                        with self.assertRaisesRegex(ValueError, "conflicting ligand scores"):
                            ligands.top(path)

    def test_identical_valid_or_all_invalid_duplicate_rows_allowed(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            self._setup_run(root, [
                "a,A,B,X,1,0,1,0.9\n",
                "a,A,B,X,1,0,1.0,.9\n",
                "a,A,B,X,1,1,-1.0,1.5\n",
                "a,A,B,X,1,1,3.0,0.2\n",
            ])
            self.assertEqual(ligands.top(path), {("a", "A", "B", "X"): (1.0, 0.9)})

            self._setup_run(root, [
                "a,A,B,X,1,0,,\n",
                "a,A,B,X,1,0,nan,0.9\n",
                "a,A,B,X,1,0,-1.0,0.9\n",
            ])
            self.assertEqual(ligands.top(path), {})


if __name__ == "__main__":
    unittest.main()
