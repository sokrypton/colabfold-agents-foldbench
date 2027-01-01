import contextlib
import csv
import io
import math
import os
import tarfile
import tempfile
import unittest

import bonds

HEAD = "data_x\nloop_\n" + "".join(f"_atom_site.{k}\n" for k in
        ("group_PDB", "label_atom_id", "label_asym_id", "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z"))
HEAD_MODEL = HEAD + "_atom_site.pdbx_PDB_model_num\n"


def cif(gap, chain="A", n_ca=1.458, ca_c=1.525):
    """Three residues on a line, the C-N bond `gap` long."""
    x, out = 0.0, HEAD
    for r in (1, 2, 3):
        for name, step in (("N", n_ca), ("CA", ca_c), ("C", gap)):
            out += f"ATOM {name} {chain} {r} {x:.4f} 0 0\n"
            x += step
    return out + "#\n"


class Bonds(unittest.TestCase):
    def test_folder_archive_and_copies(self):
        with tempfile.TemporaryDirectory() as d:
            t = os.path.join(d, "run", "pred", "1abc")
            os.makedirs(t)
            for name, gap in (("s0.cif", 1.319), ("s1.cif", 1.339), ("best.cif", 1.339)):
                with open(os.path.join(t, name), "w") as f:
                    f.write(cif(gap))
            rows = {r["bond"]: r for r in bonds.measure(os.path.join(d, "run"))}
            self.assertEqual((rows["C-N"]["structures"], rows["C-N"]["bonds"], rows["N-CA"]["bonds"]), (2, 4, 6))
            self.assertAlmostEqual(rows["C-N"]["mean"], 1.329, 4)
            self.assertAlmostEqual(rows["C-N"]["sd"], 0.01, 4)
            self.assertAlmostEqual(rows["CA-C"]["sd"], 0, 4)
            with tarfile.open(os.path.join(d, "run.tgz"), "w:gz") as a:
                a.add(os.path.join(d, "run"), "run")
            again = {r["bond"]: r for r in bonds.measure(os.path.join(d, "run.tgz"))}
            self.assertEqual({k: v for k, v in again["C-N"].items() if k != "run"}, {k: v for k, v in rows["C-N"].items() if k != "run"})

    def test_failed_folds_do_not_enter_bond_statistics(self):
        with tempfile.TemporaryDirectory() as d:
            root = os.path.join(d, "run")
            for target, gap in (("ok", 1.329), ("bad", 1.429)):
                folder = os.path.join(root, "pred", target)
                os.makedirs(folder)
                with open(os.path.join(folder, target + ".cif"), "w") as f:
                    f.write(cif(gap))
            status = os.path.join(root, "status.csv")
            with open(status, "w") as f:
                f.write("pdb_id,exit\nok,0\nbad,1\n")
            archive = os.path.join(d, "run.tgz")
            for partial in (False, True):
                if partial:
                    with open(os.path.join(root, "pred", "bad", "bad.cif"), "w") as f:
                        f.write(cif(1.429).replace("0.0000", "?"))
                    with open(status, "w") as f:
                        f.write("pdb_id,exit\nbad,running\n")
                with tarfile.open(archive, "w:gz") as t:
                    t.add(os.path.join(root, "pred"), "./run/pred")
                    t.add(status, "run/status.csv")
                for source in (root, archive):
                    row = bonds.measure(source)[0]
                    self.assertEqual((row["structures"], row["bonds"]), (1, 2))
                    self.assertAlmostEqual(row["mean"], 1.329)
            os.remove(status)
            with self.assertRaises(ValueError):
                bonds.measure(root)

    def test_rendered_winner_and_evaluation_copy(self):
        with tempfile.TemporaryDirectory() as d:
            run = os.path.join(d, "run")
            paths = []

            def write(folder, stem, gap):
                p = os.path.join(run, folder, stem + ".cif")
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "w") as f:
                    f.write("data_" + stem + "\n#\n_entry.id '" + stem + "'\n#\n")
                    f.write(cif(gap).split("\n", 1)[1])
                paths.append(p)

            # Two independent samples match the winner. Only the extra
            # rendering of that winner should disappear.
            write("pred/a", "a", 1.319)
            write("pred/a", "a_sample0", 1.319)
            write("pred/a", "a_sample1", 1.319)
            write("pred/b", "b", 1.339)
            write("pred/b", "b_seed42_sample0", 1.339)
            write("pred/c", "c", 1.339)
            write("eval/post", "a_seed1_sample0", 1.319)

            archive = os.path.join(d, "run.tgz")
            with tarfile.open(archive, "w:gz") as a:
                for p in reversed(paths):
                    a.add(p, arcname=os.path.relpath(p, d))
            for source in (run, archive):
                with self.subTest(source=source):
                    r = bonds.measure(source)[0]
                    self.assertEqual((r["structures"], r["bonds"]), (4, 8))
                    self.assertAlmostEqual(r["mean"], 1.329, 4)

    def test_broken_bonds_are_counted_apart(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a.cif"), "w") as f:
                f.write(cif(1.329))
            with open(os.path.join(d, "b.cif"), "w") as f:
                f.write(cif(3.0))
            r = bonds.measure(d)[0]
            self.assertEqual((r["bonds"], r["broken"]), (4, 0.5))
            self.assertAlmostEqual(r["sd"], 0, 4)

    def test_chains_do_not_join(self):
        self.assertEqual(sum(k == "C-N" for k, _ in bonds.bonds({("A", 1, "C"): (0, 0, 0), ("B", 2, "N"): (1, 0, 0)})), 0)

    def test_healthy_stdout_and_csv(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = os.path.join(d, "healthy")
            os.makedirs(run_dir)
            with open(os.path.join(run_dir, "a.cif"), "w") as f:
                f.write(cif(1.319))
            with open(os.path.join(run_dir, "b.cif"), "w") as f:
                f.write(cif(1.339))
            csv_path = os.path.join(d, "out.csv")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                bonds.main([run_dir, f"--csv={csv_path}"])
            out = buf.getvalue()
            self.assertIn("C-N", out)
            self.assertIn("1.3290", out)
            self.assertIn("0.0100", out)
            self.assertIn("0.000%", out)
            with open(csv_path, newline="") as f:
                csv_rows = {r["bond"]: r for r in csv.DictReader(f)}
            self.assertEqual(set(csv_rows), {"C-N", "N-CA", "CA-C"})
            self.assertAlmostEqual(float(csv_rows["C-N"]["mean"]), 1.329, 4)
            self.assertAlmostEqual(float(csv_rows["C-N"]["sd"]), 0.01, 4)
            self.assertAlmostEqual(float(csv_rows["C-N"]["broken"]), 0.0, 6)

    def test_pool_prints_counts_even_when_percentages_round_together(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run.csv")
            for broken in (5, 6, 7):
                total = {kind: [287254 - broken, 0., 0., broken] for kind in bonds.IDEAL}
                rows = bonds.summary("run", 242, total)
                with open(path, "w", newline="") as f:
                    writer = csv.DictWriter(f, rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    bonds.main(["--pool", path])
                line = next(line for line in buf.getvalue().splitlines() if "C-N" in line)
                self.assertEqual(line.split()[-2:], ["0.002%", str(broken)])

    def test_pool_saved_reports_matches_all_structures(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            paths = []
            for seed, gaps in enumerate(((1.31,), (1.33, 1.35, 3.0), (3.0,))):
                folder = os.path.join(d, f"run{seed}")
                os.mkdir(folder)
                for i, gap in enumerate(gaps):
                    with open(os.path.join(folder, f"{i}.cif"), "w") as f:
                        f.write(cif(gap))
                paths.append(folder + ".csv")
                bonds.main([folder, "--csv=" + paths[-1]])
            expected = bonds.measure(d)
            out = os.path.join(d, "all.csv")
            bonds.main(["--pool", *paths, "--csv=" + out])
            with open(out, newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["bond"] for r in rows], list(bonds.IDEAL))
            for row, ref in zip(rows, expected):
                for key in ("structures", "bonds", "mean", "sd", "broken"):
                    self.assertAlmostEqual(float(row[key]), ref[key])
            self.assertTrue(math.isnan(bonds.pool(paths[-1:])[0]["sd"]))
            with self.assertRaises(SystemExit):
                bonds.main(["--pool", paths[0], paths[0]])
            with self.assertRaises(SystemExit):
                bonds.main(["--pool", paths[0], "--csv=" + paths[0]])
            with self.assertRaises(SystemExit):
                bonds.main(["--pool", *paths, out])
            with open(paths[0], newline="") as f:
                bad = list(csv.DictReader(f))
            bad[0]["sd"] = "nan"
            with open(paths[0], "w", newline="") as f:
                w = csv.DictWriter(f, bad[0])
                w.writeheader()
                w.writerows(bad)
            with self.assertRaises(SystemExit):
                bonds.main(["--pool", *paths])
            with open(paths[0], "w") as f:
                f.write("run,structures,bond,bonds,mean,sd,broken\ns0,1,C-N,2,1.33,0,0\n")
            with self.assertRaises(SystemExit):
                bonds.main(["--pool", *paths])

    def test_nonfinite_coordinates_counted_as_broken(self):
        with tempfile.TemporaryDirectory() as d:
            for name, gap in (("ok0.cif", 1.319), ("ok1.cif", 1.339)):
                with open(os.path.join(d, name), "w") as f:
                    f.write(cif(gap))
            bad = (
                HEAD
                + "ATOM N A 1 0.0 0 0\n"
                + "ATOM CA A 1 1.458 0 0\n"
                + "ATOM C A 1 2.983 0 0\n"
                + "ATOM N A 2 nan 0 0\n"
                + "ATOM CA A 2 inf 0 0\n"
                + "ATOM C A 2 -inf 0 0\n"
                + "#\n"
            )
            with open(os.path.join(d, "bad.cif"), "w") as f:
                f.write(bad)
            rows = {r["bond"]: r for r in bonds.measure(d)}
            # C-N: 4 finite (mean 1.329, sd 0.01) + 1 NaN broken -> 5 total, broken = 1/5
            self.assertEqual(rows["C-N"]["bonds"], 5)
            self.assertAlmostEqual(rows["C-N"]["mean"], 1.329, 4)
            self.assertAlmostEqual(rows["C-N"]["sd"], 0.01, 4)
            self.assertAlmostEqual(rows["C-N"]["broken"], 0.2, 6)
            # N-CA and CA-C: 6 + 1 finite, 1 non-finite broken -> 8 total, broken = 1/8
            self.assertEqual(rows["N-CA"]["bonds"], 8)
            self.assertAlmostEqual(rows["N-CA"]["mean"], 1.458, 4)
            self.assertAlmostEqual(rows["N-CA"]["sd"], 0.0, 4)
            self.assertAlmostEqual(rows["N-CA"]["broken"], 0.125, 6)
            self.assertEqual(rows["CA-C"]["bonds"], 8)
            self.assertAlmostEqual(rows["CA-C"]["mean"], 1.525, 4)
            self.assertAlmostEqual(rows["CA-C"]["sd"], 0.0, 4)
            self.assertAlmostEqual(rows["CA-C"]["broken"], 0.125, 6)

    def test_all_broken_single_kind_and_all_kinds(self):
        with tempfile.TemporaryDirectory() as d:
            # Single kind (C-N) 100% broken
            one = os.path.join(d, "one")
            os.makedirs(one)
            with open(os.path.join(one, "a.cif"), "w") as f:
                f.write(cif(3.0))
            rows = {r["bond"]: r for r in bonds.measure(one)}
            self.assertEqual(set(rows), {"C-N", "N-CA", "CA-C"})
            self.assertEqual(rows["C-N"]["bonds"], 2)
            self.assertEqual(rows["C-N"]["broken"], 1.0)
            self.assertTrue(math.isnan(rows["C-N"]["mean"]))
            self.assertTrue(math.isnan(rows["C-N"]["sd"]))
            self.assertAlmostEqual(rows["N-CA"]["mean"], 1.458, 4)
            self.assertEqual(rows["N-CA"]["broken"], 0.0)

            # All 3 kinds 100% broken (including NaN)
            all_bad = os.path.join(d, "all_bad")
            os.makedirs(all_bad)
            with open(os.path.join(all_bad, "a.cif"), "w") as f:
                f.write(cif(3.0, n_ca=3.0, ca_c=3.0))
            with open(os.path.join(all_bad, "b.cif"), "w") as f:
                f.write(
                    HEAD
                    + "ATOM N A 1 nan 0 0\n"
                    + "ATOM CA A 1 0 0 0\n"
                    + "ATOM C A 1 inf 0 0\n"
                    + "#\n"
                )
            csv_path = os.path.join(d, "all_bad.csv")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                bonds.main([all_bad, f"--csv={csv_path}"])
            out = buf.getvalue()
            self.assertEqual(out.count("100.000%"), 3)
            with open(csv_path, newline="") as f:
                csv_rows = {r["bond"]: r for r in csv.DictReader(f)}
            self.assertEqual(set(csv_rows), {"C-N", "N-CA", "CA-C"})
            for kind, expected_n in (("C-N", 2), ("N-CA", 4), ("CA-C", 4)):
                self.assertEqual(int(csv_rows[kind]["bonds"]), expected_n)
                self.assertEqual(float(csv_rows[kind]["broken"]), 1.0)
                self.assertTrue(math.isnan(float(csv_rows[kind]["mean"])))
                self.assertTrue(math.isnan(float(csv_rows[kind]["sd"])))

            # Truly empty structure still reports no predicted backbone found
            empty = os.path.join(d, "empty")
            os.makedirs(empty)
            with open(os.path.join(empty, "x.cif"), "w") as f:
                f.write(HEAD + "#\n")
            self.assertEqual(bonds.measure(empty), [])
            with self.assertRaises(SystemExit) as cm:
                with contextlib.redirect_stdout(io.StringIO()):
                    bonds.main([empty])
            self.assertIn("no predicted backbone found", str(cm.exception))

    def test_scored_run_dir_and_archive_ignore_eval_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = os.path.join(d, "run")
            pred = os.path.join(run_dir, "pred", "1abc")
            post = os.path.join(run_dir, "eval", "post")
            crystal = os.path.join(run_dir, "eval-self", "crystal")
            for p in (pred, post, crystal):
                os.makedirs(p)
            for name, gap in (("s0.cif", 1.319), ("s1.cif", 1.339), ("1abc.cif", 1.339)):
                with open(os.path.join(pred, name), "w") as f:
                    f.write(cif(gap))
            # Postprocessed copies have different bytes (and distinct geometry here to catch leakage)
            with open(os.path.join(post, "1abc_seed0_sample0.cif"), "w") as f:
                f.write("# postprocessed\n" + cif(1.429))
            with open(os.path.join(post, "1abc_seed0_sample1.cif"), "w") as f:
                f.write("# postprocessed\n" + cif(1.429))
            # Experimental crystal structure in eval-self/crystal
            with open(os.path.join(crystal, "1abc.cif"), "w") as f:
                f.write("# crystal\n" + cif(1.229))

            rows = {r["bond"]: r for r in bonds.measure(run_dir)}
            self.assertEqual((rows["C-N"]["structures"], rows["C-N"]["bonds"]), (2, 4))
            self.assertAlmostEqual(rows["C-N"]["mean"], 1.329, 4)
            self.assertAlmostEqual(rows["C-N"]["sd"], 0.01, 4)

            # Archive with leading run directory
            tgz1 = os.path.join(d, "run.tgz")
            with tarfile.open(tgz1, "w:gz") as a:
                a.add(run_dir, "run")
            rows_tgz1 = {r["bond"]: r for r in bonds.measure(tgz1)}
            self.assertEqual((rows_tgz1["C-N"]["structures"], rows_tgz1["C-N"]["bonds"]), (2, 4))
            self.assertAlmostEqual(rows_tgz1["C-N"]["mean"], 1.329, 4)
            self.assertAlmostEqual(rows_tgz1["C-N"]["sd"], 0.01, 4)

            # Archive with ./ prefix and eval artifacts appearing BEFORE pred/
            tgz2 = os.path.join(d, "run_dot.tgz")
            with tarfile.open(tgz2, "w:gz") as a:
                a.add(post, "./eval/post")
                a.add(crystal, "./eval-self/crystal")
                a.add(pred, "./pred/1abc")
            rows_tgz2 = {r["bond"]: r for r in bonds.measure(tgz2)}
            self.assertEqual((rows_tgz2["C-N"]["structures"], rows_tgz2["C-N"]["bonds"]), (2, 4))
            self.assertAlmostEqual(rows_tgz2["C-N"]["mean"], 1.329, 4)
            self.assertAlmostEqual(rows_tgz2["C-N"]["sd"], 0.01, 4)

            # Parent directory containing scored run still excludes eval/post and eval-self/crystal
            rows_parent = {r["bond"]: r for r in bonds.measure(d)}
            self.assertEqual((rows_parent["C-N"]["structures"], rows_parent["C-N"]["bonds"]), (2, 4))
            self.assertAlmostEqual(rows_parent["C-N"]["mean"], 1.329, 4)

            # Plain directory of .cif files (without pred/, even named eval/) still works
            plain = os.path.join(d, "plain", "eval")
            os.makedirs(plain)
            with open(os.path.join(plain, "x.cif"), "w") as f:
                f.write(cif(1.329))
            rows_plain = {r["bond"]: r for r in bonds.measure(os.path.join(d, "plain"))}
            self.assertEqual((rows_plain["C-N"]["structures"], rows_plain["C-N"]["bonds"]), (1, 2))
            self.assertAlmostEqual(rows_plain["C-N"]["mean"], 1.329, 4)

    def test_multimodel_cif_uses_first_model_only(self):
        text = (
            HEAD_MODEL
            + "HETATM O B . 9.0 9.0 9.0 1\n"
            + "ATOM N A 1 0.0000 0 0 1\n"
            + "ATOM CA A 1 1.4580 0 0 1\n"
            + "ATOM C A 1 2.9830 0 0 1\n"
            # Residue 2 in model 1 is missing N
            + "ATOM CA A 2 5.7700 0 0 1\n"
            + "ATOM C A 2 7.2950 0 0 1\n"
            # Model 2 has residue 2 N (must NOT leak into model 1)
            + "ATOM N A 1 0.0000 0 0 2\n"
            + "ATOM CA A 1 1.4580 0 0 2\n"
            + "ATOM C A 1 2.9830 0 0 2\n"
            + "ATOM N A 2 10.0000 0 0 2\n"
            + "ATOM CA A 2 11.4580 0 0 2\n"
            + "ATOM C A 2 12.9830 0 0 2\n"
            + "#\n"
        )
        at = bonds.atoms(text)
        self.assertIn(("A", 1, "C"), at)
        self.assertIn(("A", 2, "CA"), at)
        self.assertNotIn(("A", 2, "N"), at)
        got = list(bonds.bonds(at))
        self.assertEqual(sum(k == "C-N" for k, _ in got), 0)
        self.assertEqual(sum(k == "N-CA" for k, _ in got), 1)
        self.assertEqual(sum(k == "CA-C" for k, _ in got), 2)

        # Leading HETATM with '?' or '.' in pdbx_PDB_model_num must not lock out model 1
        for missing_token in ("?", "."):
            text_missing = (
                HEAD_MODEL
                + f"HETATM O B . 9.0 9.0 9.0 {missing_token}\n"
                + "ATOM N A 1 0.0000 0 0 1\n"
                + "ATOM CA A 1 1.4580 0 0 1\n"
                + "ATOM C A 1 2.9830 0 0 1\n"
                + "ATOM N A 2 10.0000 0 0 2\n"
                + "#\n"
            )
            at_m = bonds.atoms(text_missing)
            self.assertEqual(set(at_m), {("A", 1, "N"), ("A", 1, "CA"), ("A", 1, "C")})

        # Quoted '1' / "1" before unquoted 1 must normalize to the same first model, skipping model 2
        text_quoted = (
            HEAD_MODEL
            + "HETATM O B . 9.0 9.0 9.0 '1'\n"
            + 'ATOM N A 1 0.0000 0 0 "1"\n'
            + "ATOM CA A 1 1.4580 0 0 1\n"
            + "ATOM C A 1 2.9830 0 0 1\n"
            + "ATOM N A 2 10.0000 0 0 '2'\n"
            + "ATOM CA A 2 11.4580 0 0 2\n"
            + "#\n"
        )
        at_q = bonds.atoms(text_quoted)
        self.assertEqual(set(at_q), {("A", 1, "N"), ("A", 1, "CA"), ("A", 1, "C")})


if __name__ == "__main__":
    unittest.main()
