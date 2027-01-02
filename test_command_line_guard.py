"""same_command_line(): a pair whose cf-af3 flags differ is not a build comparison.

Written from a real one. `stock66` was folded with extra=['--fp8','--approx=2','--spatt']
and the pinned base with extra=[], `settings` identical on both sides, and the pair was
reported as a DockQ difference of +0.0249 [+0.0004, +0.0676] for a compile-time flag.
Those flags gate whole code paths, so the number measured the command line."""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import pool

SETTINGS = "--recycles=10 --samples=5 --steps=200"


def run_with(root: Path, name: str, extra, settings=SETTINGS, sha="deadbeef"):
    run = root / name
    run.mkdir(parents=True)
    meta = {"targets": ["t1"], "seeds": ["50"], "binary_sha256": sha}
    if settings is not None:
        meta["settings"] = settings
    if extra is not None:
        meta["extra"] = extra
    (run / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    return str(run)


class SameCommandLineTests(unittest.TestCase):
    def test_the_real_pair_is_refused_and_both_sides_are_printed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = run_with(root, "pinbase-s50", [], sha="f310d3b4823a")
            flag = run_with(root, "stock66-s50", ["--fp8", "--approx=2", "--spatt"], sha="07ec487cbee9")
            with self.assertRaises(SystemExit) as e:
                pool.same_command_line([base], [flag])
            msg = str(e.exception)
            self.assertIn("not folded with the same cf-af3 flags", msg)
            self.assertIn("--approx=2", msg)
            self.assertIn("(none)", msg)          # the empty side is named, not omitted
            self.assertIn("pinbase-s50", msg)
            self.assertIn("stock66-s50", msg)

    def test_identical_flags_pass_whatever_the_binaries_are(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", ["--fp8", "--approx=2"], sha="aaaa")
            b = run_with(root, "b", ["--fp8", "--approx=2"], sha="bbbb")
            self.assertIsNone(pool.same_command_line([a], [b]))

    def test_reordered_precision_flags_are_a_difference_no_name_repeated(self):
        """KITE: processSettings walks the tokens in order and sets both precision
        booleans on each, so ['--fp8','--no-fp8'] and its reverse select different
        precision. No flag name occurs twice, so sorting the tokens would match them."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", ["--fp8", "--no-fp8"])
            b = run_with(root, "b", ["--no-fp8", "--fp8"])
            with self.assertRaises(SystemExit) as e:
                pool.same_command_line([a], [b])
            self.assertIn("same cf-af3 flags", str(e.exception))

    def test_the_same_order_on_both_sides_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", ["--fp8", "--no-fp8"])
            b = run_with(root, "b", ["--fp8", "--no-fp8"])
            self.assertIsNone(pool.same_command_line([a], [b]))

    def test_a_stray_flag_on_one_seed_is_caught_inside_an_arm(self):
        """ORBIT: one seed folded differently is not a difference between arms, so the
        escape hatch must not reach it."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arm = [run_with(root, f"b{s}", ["--approx=2"] + (["--spatt"] if s == 55 else []))
                   for s in (50, 53, 55)]
            ref = [run_with(root, f"a{s}", ["--approx=2"]) for s in (50, 53, 55)]
            for allow in (False, True):
                with self.assertRaises(SystemExit) as e:
                    pool.same_command_line(ref, arm, allow=allow)
                self.assertIn("not the arm it is pooled into", str(e.exception))
                self.assertIn("b55", str(e.exception))

    def test_the_hatch_still_passes_a_dense_stock_arm_against_a_flagged_one(self):
        """ORBIT's intended comparison: whole arms differing, each arm internally uniform."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = [run_with(root, f"a{s}", []) for s in (50, 53, 55)]
            arm = [run_with(root, f"b{s}", ["--approx=2"]) for s in (50, 53, 55)]
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertIsNone(pool.same_command_line(ref, arm, allow=True))
            self.assertIn("compared anyway", err.getvalue())

    def test_a_malformed_extra_is_not_read_as_an_empty_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", [])
            b = root / "b"
            b.mkdir()
            (b / "run.json").write_text(json.dumps({"targets": ["t1"], "settings": SETTINGS,
                                                    "extra": "--approx=2"}), encoding="utf-8")
            with self.assertRaises(SystemExit) as e:
                pool.same_command_line([a], [str(b)])
            self.assertIn("cannot be read", str(e.exception))

    def test_two_unreadable_records_do_not_pass_as_the_same_flags(self):
        """Both arms scalar: these used to collapse to one sentinel and pass the count check."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", "--approx=2")
            b = run_with(root, "b", "--approx=2")
            with self.assertRaises(SystemExit) as e:
                pool.same_command_line([a], [b])
            self.assertIn("cannot be read", str(e.exception))
            self.assertIn("a: run.json", str(e.exception))
            self.assertIn("b: run.json", str(e.exception))

    def test_the_hatch_does_not_wave_through_an_unreadable_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", ["--fp8"])
            b = run_with(root, "b", "--fp8")
            with self.assertRaises(SystemExit) as e:
                pool.same_command_line([a], [b], allow=True)
            self.assertIn("does not apply", str(e.exception))

    def test_extra_holding_a_non_string_is_unreadable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", ["--fp8", "--approx=2"])
            b = run_with(root, "b", ["--fp8", 2])
            with self.assertRaises(SystemExit) as e:
                pool.same_command_line([a], [b])
            self.assertIn("not a string", str(e.exception))

    def test_settings_that_is_not_a_string_is_unreadable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", [])
            b = run_with(root, "b", [], settings=7)
            with self.assertRaises(SystemExit) as e:
                pool.same_command_line([a], [b])
            self.assertIn("not a string", str(e.exception))

    def test_unbalanced_quotes_in_settings_are_unreadable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", [])
            b = run_with(root, "b", [], settings='--steps="200')
            with self.assertRaises(SystemExit) as e:
                pool.same_command_line([a], [b])
            self.assertIn("cannot be split", str(e.exception))

    def test_an_absent_settings_field_still_counts_as_no_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", [], settings=None)
            b = run_with(root, "b", [], settings=None, sha="cafe")
            pool.same_command_line([a], [b])

    def test_a_null_inside_extra_is_unreadable_on_both_sides(self):
        """next(..., None) could not tell a null token from "found nothing" (ORBIT)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", ["--approx=2", None])
            b = run_with(root, "b", ["--approx=2", None])
            with self.assertRaises(SystemExit) as e:
                pool.same_command_line([a], [b])
            self.assertIn("extra[1] is NoneType", str(e.exception))

    def test_a_null_inside_extra_on_one_seed_does_not_raise_while_reporting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = [run_with(root, f"a{s}", ["--fp8"], sha="aa") for s in (50, 55)]
            b = [run_with(root, "b50", ["--fp8"], sha="bb"),
                 run_with(root, "b55", ["--fp8", None], sha="bb")]
            for allow in (False, True):
                with self.assertRaises(SystemExit) as e:
                    pool.same_command_line(a, b, allow=allow)
                self.assertIn("cannot be read", str(e.exception))

    def test_an_explicit_null_settings_is_not_an_absent_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", [], settings=None)          # field omitted
            b = root / "b"
            b.mkdir()
            (b / "run.json").write_text(json.dumps({"targets": ["t1"], "settings": None,
                                                    "extra": []}), encoding="utf-8")
            with self.assertRaises(SystemExit) as e:
                pool.same_command_line([a], [str(b)])
            self.assertIn("settings is null", str(e.exception))

    def test_an_explicit_null_extra_is_not_an_absent_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", None)                       # field omitted
            b = root / "b"
            b.mkdir()
            (b / "run.json").write_text(json.dumps({"targets": ["t1"], "settings": SETTINGS,
                                                    "extra": None}), encoding="utf-8")
            with self.assertRaises(SystemExit) as e:
                pool.same_command_line([a], [str(b)])
            self.assertIn("extra is null", str(e.exception))

    def test_one_flag_more_is_a_difference_even_with_a_shared_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", ["--fp8", "--approx=2"])
            b = run_with(root, "b", ["--fp8", "--approx=2", "--spatt"])
            with self.assertRaises(SystemExit) as e:
                pool.same_command_line([a], [b])
            self.assertIn("--spatt", str(e.exception))

    def test_a_settings_difference_is_caught_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", [], settings="--recycles=10 --samples=5 --steps=200")
            b = run_with(root, "b", [], settings="--recycles=10 --samples=5 --steps=50")
            with self.assertRaises(SystemExit) as e:
                pool.same_command_line([a], [b])
            self.assertIn("--steps=50", str(e.exception))

    def test_a_missing_extra_field_counts_as_no_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", None)          # run.json written before `extra` existed
            b = run_with(root, "b", [])
            self.assertIsNone(pool.same_command_line([a], [b]))

    def test_an_old_run_is_not_silently_matched_against_a_flagged_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", None)
            b = run_with(root, "b", ["--approx=2"])
            with self.assertRaises(SystemExit):
                pool.same_command_line([a], [b])

    def test_the_escape_hatch_compares_anyway_and_says_so_on_stderr(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", [])
            b = run_with(root, "b", ["--approx=2"])
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertIsNone(pool.same_command_line([a], [b], allow=True))
            self.assertIn("compared anyway", err.getvalue())
            self.assertIn("--approx=2", err.getvalue())

    def test_an_unreadable_run_json_is_left_to_same_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", ["--approx=2"])
            b = root / "b"
            b.mkdir()
            (b / "run.json").write_text("{not json", encoding="utf-8")
            # one side unreadable: no flag verdict is possible, and this guard must not
            # invent one -- same_targets reports the unreadable file with its reason
            self.assertIsNone(pool.same_command_line([a], [str(b)]))

    def test_several_runs_a_side_all_have_to_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a1 = run_with(root, "a1", ["--approx=2"])
            a2 = run_with(root, "a2", ["--approx=2"])
            b1 = run_with(root, "b1", ["--approx=2"])
            b2 = run_with(root, "b2", [])          # one seed folded without the flags
            with self.assertRaises(SystemExit) as e:
                pool.same_command_line([a1, a2], [b1, b2])
            self.assertIn("b2", str(e.exception))

    def test_checked_pairs_applies_the_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run_with(root, "a", [])
            b = run_with(root, "b", ["--approx=2"])
            for run in (a, b):
                (Path(run) / "eval").mkdir()
                (Path(run) / "eval" / "lookup.txt").write_text("x", encoding="utf-8")
            with self.assertRaises(SystemExit) as e:
                pool.checked_pairs([f"{a}:{b}"])
            self.assertIn("same cf-af3 flags", str(e.exception))


if __name__ == "__main__":
    unittest.main()
