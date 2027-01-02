"""Regression tests for the coverage guard (pool.same_coverage) and pool.shortfall_cause.

Why these exist. On 2027-01-01 a paired comparison ran with its reference arm scored on
38 interfaces and its candidate arm on 44. The cause was not the fold: the reference run's
eval/run/prediction_reference.csv listed 21 targets instead of 22, so FoldBench's evaluator
received NaN for 9bt4-assembly1's prediction_path, os.path.exists(NaN) raised
TypeError: stat: path should be string, bytes, os.PathLike or integer, not float,
a blanket except swallowed it, and score.py reported "interface_protein_protein 4 of 10"
with unscorable 0 and exit status 0. compare.py then said only "6 only the mode scored,
left out" and produced a number. Nothing in the pipeline refused.

These tests pin the contract:
  - a run short of interfaces for a reason coverage.csv does not explain stops a comparison;
  - an interface that even the crystal cannot score is not such a reason, since every run
    shares it;
  - the check is per pair and against the targets that pair compares, so a run scored over a
    wider panel than --subset asks for is not reported as short;
  - where coverage.csv names the scored interfaces, two arms short by the same count on
    different interfaces are caught; where it does not, the message says the check cannot see
    that rather than implying it passed;
  - the three causes of a shortfall need different remedies and are not collapsed.
"""
import csv
import json
import os
import subprocess
import sys
import shutil
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pool  # noqa: E402

PP = "interface_protein_protein"
DNA = "interface_protein_dna"
# the two 7uyn interfaces DockQ v2 fails on even with the crystal as the prediction
UNSCORABLE = ("7uyn-assembly1:A-B", "7uyn-assembly1:A-C")


def ids_for(target, n, first=0):
    return tuple("%s:%s-%s" % (target, chr(65 + i), chr(75 + i)) for i in range(first, first + n))


def write_coverage(run: Path, rows, name_scored=True):
    """rows: (task, asked, scored_ids, unscorable_ids). scored is len(scored_ids)."""
    run.mkdir(parents=True, exist_ok=True)
    fields = ["task", "asked", "scored", "unscorable", "unscorable_ids"]
    if name_scored:
        fields.append("scored_ids")
    with open(run / "coverage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for task, asked, scored_ids, uns in rows:
            row = {"task": task, "asked": asked, "scored": len(scored_ids),
                   "unscorable": len(uns), "unscorable_ids": " ".join(uns)}
            if name_scored:
                row["scored_ids"] = " ".join(scored_ids)
            w.writerow(row)
    return run


def full(target="9bt4-assembly1"):
    return [(PP, 10, ids_for(target, 10), ()),
            (DNA, 20, ids_for("8g86-assembly1", 18), UNSCORABLE)]


class CoverageGuard(unittest.TestCase):
    """coverage.csv names the scored interfaces: the check is exact."""

    def test_equal_coverage_passes(self):
        with tempfile.TemporaryDirectory() as td:
            a = write_coverage(Path(td) / "off", full())
            b = write_coverage(Path(td) / "on", full())
            pool.same_coverage([str(a)], [str(b)], None)       # must not raise

    def test_unscorable_by_target_is_not_a_difference(self):
        """Both arms miss the same two 7uyn interfaces: that is the target, not the run."""
        with tempfile.TemporaryDirectory() as td:
            a = write_coverage(Path(td) / "off", full())
            b = write_coverage(Path(td) / "on", full())
            self.assertEqual(pool.coverage_of(str(a))[DNA][1], 18)
            pool.same_coverage([str(a)], [str(b)], None)       # must not raise

    def test_short_arm_stops_the_comparison(self):
        """The seed 53 case: 4 of 10 on one side, 10 of 10 on the other, unscorable 0 on both."""
        with tempfile.TemporaryDirectory() as td:
            short = [(PP, 10, ids_for("9bt4-assembly1", 4), ()),
                     (DNA, 20, ids_for("8g86-assembly1", 18), UNSCORABLE)]
            a = write_coverage(Path(td) / "off", short)
            b = write_coverage(Path(td) / "on", full())
            with self.assertRaises(SystemExit) as caught:
                pool.same_coverage([str(a)], [str(b)], None)
            message = str(caught.exception)
            self.assertIn("interface_protein_protein 4/10", message)
            self.assertIn("repaired by score.py alone and needs no", message)
            self.assertIn("GPU", message)

    def test_equal_counts_on_different_interfaces_are_caught(self):
        """PLUMB: two arms 9/10 on DIFFERENT interfaces pass a count check and must not pass this one."""
        with tempfile.TemporaryDirectory() as td:
            a = write_coverage(Path(td) / "off",
                               [(PP, 10, ids_for("9bt4-assembly1", 9, first=0), ())])
            b = write_coverage(Path(td) / "on",
                               [(PP, 10, ids_for("9bt4-assembly1", 9, first=1), ())])
            self.assertEqual(pool.coverage_of(str(a))[PP][1], pool.coverage_of(str(b))[PP][1])
            with self.assertRaises(SystemExit) as caught:
                pool.same_coverage([str(a)], [str(b)], None)
            message = str(caught.exception)
            self.assertIn("missing from", message)
            # it must name the interface that differs, not just a count
            self.assertIn("9bt4-assembly1:A-K", message)

    def test_wider_panel_with_the_same_subset_passes(self):
        """PLUMB: an arm scored over targets outside --subset is wider, not short."""
        with tempfile.TemporaryDirectory() as td:
            inside = ids_for("9bt4-assembly1", 10)
            outside = ids_for("7txy-assembly1", 6)
            a = write_coverage(Path(td) / "narrow", [(PP, 10, inside, ())])
            b = write_coverage(Path(td) / "wide", [(PP, 16, inside + outside, ())])
            pool.same_coverage([str(a)], [str(b)], {"9bt4-assembly1"})      # must not raise
            # and without a subset the extra rows are a real difference
            with self.assertRaises(SystemExit):
                pool.same_coverage([str(a)], [str(b)], None)

    def test_difference_can_be_allowed_explicitly(self):
        with tempfile.TemporaryDirectory() as td:
            a = write_coverage(Path(td) / "off", [(PP, 10, ids_for("9bt4-assembly1", 4), ())])
            b = write_coverage(Path(td) / "on", [(PP, 10, ids_for("9bt4-assembly1", 10), ())])
            pool.same_coverage([str(a)], [str(b)], None, allow=True)        # warns, does not raise

    def test_run_without_coverage_csv_is_not_guarded(self):
        """A run scored before coverage.csv existed cannot be checked and must not be refused."""
        with tempfile.TemporaryDirectory() as td:
            a = write_coverage(Path(td) / "off", full())
            b = Path(td) / "old"
            b.mkdir()
            self.assertIsNone(pool.coverage_of(str(b)))
            pool.same_coverage([str(a)], [str(b)], None)       # must not raise


class CountOnlyFallback(unittest.TestCase):
    """coverage.csv without scored_ids: the check is weaker and must say so."""

    def test_complete_runs_of_different_widths_pass(self):
        with tempfile.TemporaryDirectory() as td:
            a = write_coverage(Path(td) / "narrow", [(PP, 10, ids_for("9bt4-assembly1", 10), ())],
                               name_scored=False)
            b = write_coverage(Path(td) / "wide", [(PP, 16, ids_for("9bt4-assembly1", 16), ())],
                               name_scored=False)
            self.assertIsNone(pool.coverage_of(str(a))[PP][4])
            pool.same_coverage([str(a)], [str(b)], None)       # must not raise

    def test_incomplete_run_still_stops_and_states_its_limit(self):
        with tempfile.TemporaryDirectory() as td:
            a = write_coverage(Path(td) / "off", [(PP, 10, ids_for("9bt4-assembly1", 4), ())],
                               name_scored=False)
            b = write_coverage(Path(td) / "on", [(PP, 10, ids_for("9bt4-assembly1", 10), ())],
                               name_scored=False)
            with self.assertRaises(SystemExit) as caught:
                pool.same_coverage([str(a)], [str(b)], None)
            message = str(caught.exception)
            self.assertIn("interface_protein_protein 4/10", message)
            # it must not imply it checked identity
            self.assertIn("DIFFERENT", message)
            self.assertIn("Rescore with a current score.py", message)

    def test_equal_counts_are_not_claimed_to_be_checked(self):
        """The known blind spot, pinned so it cannot be mistaken for a pass that proved something."""
        with tempfile.TemporaryDirectory() as td:
            a = write_coverage(Path(td) / "off", [(PP, 10, ids_for("9bt4-assembly1", 9, 0), ())],
                               name_scored=False)
            b = write_coverage(Path(td) / "on", [(PP, 10, ids_for("9bt4-assembly1", 9, 1), ())],
                               name_scored=False)
            with self.assertRaises(SystemExit) as caught:
                pool.same_coverage([str(a)], [str(b)], None)
            # both are short of their own request, so it stops for that reason, and says what
            # it cannot establish
            self.assertIn("cannot tell two arms short by the same count on DIFFERENT",
                          str(caught.exception))


class BothArmsShortOfTheSameInterface(unittest.TestCase):
    """ORBIT's two fixtures. Equal scored_ids used to return early, whatever each arm was
    short of; and a shortfall the run declares itself must reach the scoring rule instead."""

    def arm(self, root, name, *, listed, exit_code="0"):
        """T1 and T2 asked at seed 50, `listed` named in prediction_reference.csv."""
        run = Path(root) / name
        for t in ("T1", "T2"):
            d = run / "pred" / t
            d.mkdir(parents=True, exist_ok=True)
            (d / ("%s.cif" % t)).write_text("data_%s\n" % t)
            (d / ("%s_sample0.cif" % t)).write_text("data_%s\n" % t)
            with open(d / ("%s_ranking_scores.csv" % t), "w", newline="") as f:
                f.write("seed,sample,ranking_score\n50,0,0.9\n")
        with open(run / "status.csv", "w", newline="") as f:
            f.write("pdb_id,exit,seconds,tokens\n")
            for t in ("T1", "T2"):
                f.write("%s,%s,10.0,500\n" % (t, exit_code if t == "T2" else "0"))
        tdir = run / "eval" / "targets"
        tdir.mkdir(parents=True, exist_ok=True)
        with open(tdir / (PP + ".csv"), "w", newline="") as f:
            f.write("pdb_id,interface_chain_id_1,interface_chain_id_2\nT1,A,B\nT2,A,B\n")
        rd = run / "eval" / "run"
        rd.mkdir(parents=True, exist_ok=True)
        with open(rd / "prediction_reference.csv", "w", newline="") as f:
            f.write("pdb_id,seed,sample,ranking_score,prediction_path\n")
            for t in listed:
                f.write("%s,50,0,0.9,%s\n" % (t, run / "pred" / t / ("%s_sample0.cif" % t)))
        write_coverage(run, [(PP, 2, tuple("%s:A-B" % t for t in listed), ())])
        return str(run)

    def test_equal_scored_ids_no_longer_return_early_when_each_arm_is_stale(self):
        with tempfile.TemporaryDirectory() as td:
            a = self.arm(td, "off", listed=("T1",))
            b = self.arm(td, "on", listed=("T1",))
            # the sets are equal, which is what used to pass
            self.assertEqual(pool.coverage_of(a)[PP][4], pool.coverage_of(b)[PP][4])
            with self.assertRaises(SystemExit) as caught:
                pool.same_coverage([a], [b], None)
            message = str(caught.exception)
            self.assertIn("interface_protein_protein 1/2", message)
            self.assertIn("rescore, the fold is on disk", message)
            self.assertIn("T2", message)

    def test_a_declared_failure_reaches_the_scoring_rule_instead(self):
        with tempfile.TemporaryDirectory() as td:
            a = self.arm(td, "off", listed=("T1", "T2"))
            b = self.arm(td, "on", listed=("T1",), exit_code="1")
            with self.assertRaises(SystemExit) as caught:
                pool.same_coverage([a], [b], None)
            # it still stops, because the arms scored different interfaces, and it says which
            message = str(caught.exception)
            self.assertIn("did not score the same interfaces", message)
            self.assertIn("T2:A-B", message)
            # but the cause is the run's own declaration, not a stale reference
            self.assertIn("non-zero exit", message)
            self.assertNotIn("rescore, the fold is on disk", message)

    def test_a_declared_failure_alone_does_not_stop_a_pair(self):
        """Both arms short of T2, the candidate declaring it: nothing here to diagnose."""
        with tempfile.TemporaryDirectory() as td:
            a = self.arm(td, "off", listed=("T1",), exit_code="1")
            b = self.arm(td, "on", listed=("T1",), exit_code="1")
            pool.same_coverage([a], [b], None)          # must not raise


class ArchiveProvenance(unittest.TestCase):
    """PLUMB: the normal archive keeps no pred/, eval/targets/ or coverage.csv, so an absent
    structure there says nothing about whether the fold ran."""

    def test_no_eval_targets_reads_as_unknown_not_as_no_cause(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "archived"
            run.mkdir()
            self.assertIsNone(pool.shortfall_cause(str(run)))

    def test_a_short_archive_is_still_reported_with_the_cause_left_open(self):
        """Short by its own coverage.csv is a recorded fact, not an inference from a missing file."""
        with tempfile.TemporaryDirectory() as td:
            a = write_coverage(Path(td) / "off", [(PP, 10, ids_for("9bt4-assembly1", 9), ())])
            b = write_coverage(Path(td) / "on", [(PP, 10, ids_for("9bt4-assembly1", 10), ())])
            with self.assertRaises(SystemExit) as caught:
                pool.same_coverage([str(a)], [str(b)], None)
            message = str(caught.exception)
            self.assertIn("cause not determined from this run's files", message)
            self.assertNotIn("never folded", message)

    def test_a_complete_archive_passes(self):
        with tempfile.TemporaryDirectory() as td:
            ids = ids_for("9bt4-assembly1", 10)
            a = write_coverage(Path(td) / "off", [(PP, 10, ids, ())])
            b = write_coverage(Path(td) / "on", [(PP, 10, ids, ())])
            pool.same_coverage([str(a)], [str(b)], None)        # must not raise


class ScoredIdsColumn(unittest.TestCase):
    def test_count_and_ids_must_agree(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            run.mkdir()
            with open(run / "coverage.csv", "w", newline="") as f:
                f.write("task,asked,scored,unscorable,unscorable_ids,scored_ids\n")
                f.write("%s,10,9,0,,9bt4-assembly1:A-K 9bt4-assembly1:B-L\n" % PP)
            with self.assertRaises(SystemExit) as caught:
                pool.coverage_of(str(run))
            self.assertIn("names 2 ids", str(caught.exception))

    def test_unscorable_count_is_the_authority(self):
        """KITE: a truncated id list must not turn a declared unscorable into a shortfall."""
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            run.mkdir()
            with open(run / "coverage.csv", "w", newline="") as f:
                f.write("task,asked,scored,unscorable,unscorable_ids\n")
                f.write("%s,20,18,2,\n" % DNA)
            self.assertEqual(pool.coverage_of(str(run))[DNA][:3], (20, 18, 2))
class ShortfallCause(unittest.TestCase):
    """The three causes of a missing target, and the remedy each one needs.

    KITE raised the first two as a static counterexample: an earlier version of
    shortfall_cause called any target with a .cif on disk a stale reference, and so told the
    reader to rescore an output that score.py will skip again whatever it does."""

    def build(self, root, target, *, exit_code="0", top=None, ranks=False, samples=True,
              in_reference=False):
        """Lay out one run the way run.py and score.py do, then ask for `target` anyway."""
        run = Path(root)
        d = run / "pred" / target
        d.mkdir(parents=True, exist_ok=True)
        if samples:
            (d / ("%s_sample0.cif" % target)).write_text("data_%s\n" % target)
        if top is not None:
            (d / ("%s.cif" % target)).write_text(top)
        if ranks:
            with open(d / ("%s_ranking_scores.csv" % target), "w", newline="") as f:
                f.write("seed,sample,ranking_score\n50,0,0.9\n")
        with open(run / "status.csv", "w", newline="") as f:
            f.write("pdb_id,exit,seconds,tokens\n%s,%s,10.0,500\n" % (target, exit_code))
        tdir = run / "eval" / "targets"
        tdir.mkdir(parents=True, exist_ok=True)
        with open(tdir / "interface_protein_protein.csv", "w", newline="") as f:
            f.write("pdb_id,interface_chain_id_1,interface_chain_id_2\n%s,A,B\n" % target)
        rd = run / "eval" / "run"
        rd.mkdir(parents=True, exist_ok=True)
        with open(rd / "prediction_reference.csv", "w", newline="") as f:
            f.write("pdb_id,seed,sample,ranking_score,prediction_path\n")
            if in_reference:
                f.write("%s,50,0,0.9,%s\n" % (target, d / ("%s_sample0.cif" % target)))
        return str(run)

    def test_zero_byte_top_is_not_a_stale_reference(self):
        """score.py puts a zero-byte top CIF in `failed` even at exit 0, so rescoring skips it."""
        with tempfile.TemporaryDirectory() as td:
            run = self.build(td, "8zzz-assembly1", top="")
            self.assertEqual(pool.shortfall_cause(run), {"8zzz-assembly1": "incomplete output"})

    def test_samples_without_ranking_table_or_top(self):
        """Neither a ranking table nor a top CIF: score.py reaches `continue` and skips it."""
        with tempfile.TemporaryDirectory() as td:
            run = self.build(td, "8zzz-assembly1", top=None, ranks=False)
            self.assertEqual(pool.shortfall_cause(run), {"8zzz-assembly1": "incomplete output"})

    def test_complete_output_absent_from_reference_is_stale(self):
        """The seed 53 shape: the fold would pass selection, the reference row is simply gone."""
        with tempfile.TemporaryDirectory() as td:
            run = self.build(td, "8zzz-assembly1", top="data_8zzz\n", ranks=True)
            self.assertEqual(pool.shortfall_cause(run), {"8zzz-assembly1": "stale reference"})

    def test_non_zero_exit_is_a_declared_failure(self):
        """The run says so itself, so it is not a stale-input diagnostic (PLUMB)."""
        with tempfile.TemporaryDirectory() as td:
            run = self.build(td, "8zzz-assembly1", exit_code="1", top="data_8zzz\n", ranks=True)
            self.assertEqual(pool.shortfall_cause(run), {"8zzz-assembly1": "declared failure"})

    def test_no_pred_directory_infers_nothing(self):
        """A normal archive keeps no pred/, so an absent structure is not a failed fold (PLUMB)."""
        with tempfile.TemporaryDirectory() as td:
            run = self.build(td, "8zzz-assembly1", top="data_8zzz\n", ranks=True)
            shutil.rmtree(os.path.join(run, "pred"))
            self.assertEqual(pool.shortfall_cause(run), {"8zzz-assembly1": "provenance unknown"})

    def test_listed_target_is_not_a_shortfall(self):
        with tempfile.TemporaryDirectory() as td:
            run = self.build(td, "8zzz-assembly1", top="data_8zzz\n", ranks=True,
                             in_reference=True)
            self.assertEqual(pool.shortfall_cause(run), {})



class PrecisionPair(unittest.TestCase):
    """PLUMB: one cf-af3 run with --fp8 against the same one with --no-fp8 is a valid
    comparison. Nothing in this entry point may refuse a pair for sharing an executable."""

    def make(self, root, name, flags):
        run = Path(root) / name
        run.mkdir(parents=True, exist_ok=True)
        with open(run / "run.json", "w") as f:
            json.dump({"targets": ["9bt4-assembly1"], "binary": "/work/experiment/b60/cf-af3",
                       "extra": flags}, f)
        d = run / "pred" / "9bt4-assembly1"
        d.mkdir(parents=True, exist_ok=True)
        (d / "fold.log").write_text("/work/experiment/b60/cf-af3 --job=jobs/1024.json %s\n"
                                    % " ".join(flags))
        write_coverage(run, [(PP, 10, ids_for("9bt4-assembly1", 10), ())])
        return str(run)

    def test_same_binary_different_precision_is_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            a = self.make(td, "fp8", ["--fp8"])
            b = self.make(td, "nofp8", ["--no-fp8"])
            # same_coverage is the part this branch owns: it must not look at the executable
            pool.same_coverage([a], [b], {"9bt4-assembly1"})       # must not raise


class PredictionPathContract(unittest.TestCase):
    """The invariant behind all of it, swept over whatever scored runs this machine has:
    a target whose fold succeeded and whose output is complete must appear in
    eval/run/prediction_reference.csv. A target whose fold failed is excused and reported."""

    def test_every_complete_fold_is_in_the_reference(self):
        runs = sorted(p for p in (HERE / "runs").glob("*/eval/run/prediction_reference.csv"))
        checked, faulty, excused = 0, [], []
        for ref in runs:
            run = ref.parent.parent.parent
            if not (run / "coverage.csv").is_file():
                continue
            checked += 1
            for target, why in sorted(pool.shortfall_cause(str(run)).items()):
                line = "%s: %s" % (run.name, target)
                if why == "fold failed":
                    excused.append("%s (fold failed)" % line)
                else:
                    faulty.append("%s (%s)" % (line, why))
        if not checked:
            self.skipTest("no scored run on this machine")
        self.assertEqual(faulty, [], "complete folds absent from prediction_reference.csv")


if __name__ == "__main__":
    unittest.main()
