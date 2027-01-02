"""Regression tests for prepare.py, groups.py, get_inputs.py, subset.py, and ost_worker.py hardening."""
import csv
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import get_inputs
import groups
import subset


class GroupsHardeningTests(unittest.TestCase):
    def test_no_reference_runs_exits_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "reference").mkdir()
            with mock.patch.object(groups, "HERE", str(root)):
                with self.assertRaises(SystemExit) as cm:
                    groups.main()
            self.assertIn("no stock-*-s* reference runs", str(cm.exception))

    def test_target_missing_from_manifest_exits_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rd = root / "reference" / "stock-test-s00"
            rd.mkdir(parents=True)
            (rd / "run.json").write_text(json.dumps({"targets": ["missing_id"]}), encoding="utf-8")
            (root / "manifest.csv").write_text("pdb_id,tasks,tokens,model_tokens\nother,interface_protein_protein,100,100\n", encoding="utf-8")
            with mock.patch.object(groups, "HERE", str(root)):
                with self.assertRaises(SystemExit) as cm:
                    groups.main()
            self.assertIn("missing from manifest.csv", str(cm.exception))

    def test_no_matching_interface_targets_exits_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rd = root / "reference" / "stock-test-s00"
            rd.mkdir(parents=True)
            (rd / "run.json").write_text(json.dumps({"targets": ["mono_only"]}), encoding="utf-8")
            (root / "manifest.csv").write_text("pdb_id,tasks,tokens,model_tokens\nmono_only,monomer_protein,100,100\n", encoding="utf-8")
            with mock.patch.object(groups, "HERE", str(root)), \
                 mock.patch.object(groups.pool, "top", return_value={}), \
                 mock.patch.object(groups.ligands, "top", return_value={}):
                with self.assertRaises(SystemExit) as cm:
                    groups.main()
            self.assertIn("no scored targets", str(cm.exception))

    def test_write_atomic_cleans_part_on_failure(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "groups.csv"
            def fail_writer(part):
                Path(part).write_text("partial", encoding="utf-8")
                raise OSError("disk full")
            with self.assertRaises(OSError):
                groups._write_atomic(str(target), fail_writer)
            self.assertFalse(Path(str(target) + ".part").exists())
            self.assertFalse(target.exists())


class GetInputsHardeningTests(unittest.TestCase):
    def test_missing_local_archive_exits_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            args = types.SimpleNamespace(archives=td)
            with self.assertRaises(SystemExit) as cm:
                get_inputs.get("missing.tar.xz", "0" * 64, "1 MB", td, args)
            self.assertIn("archive not found", str(cm.exception))

    def test_fetch_ignores_blank_lines_and_rejects_malformed_checksums(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = root / "data"
            inp = data / "inputs"
            inp.mkdir(parents=True)
            f1 = inp / "a.json"
            f1.write_bytes(b"{}")
            digest = get_inputs.sha256(str(f1))
            (root / "SHA256SUMS").write_text(f"\n{digest} a.json\n\n", encoding="utf-8")
            args = types.SimpleNamespace(data=str(data), archives="")
            with mock.patch.object(get_inputs, "HERE", str(root)), \
                 mock.patch("builtins.print"):
                get_inputs.fetch("inputs", "unused.tar.xz", "0" * 64, "SHA256SUMS", "1 B", args)

            (root / "BADSUMS").write_text("only_one_column\n", encoding="utf-8")
            with mock.patch.object(get_inputs, "HERE", str(root)):
                with self.assertRaises(SystemExit) as cm:
                    get_inputs.fetch("inputs", "unused.tar.xz", "0" * 64, "BADSUMS", "1 B", args)
            self.assertIn("malformed checksum line", str(cm.exception))


class SubsetHardeningTests(unittest.TestCase):
    def test_malformed_manifest_rows_raise_value_error(self):
        with self.assertRaisesRegex(ValueError, "missing required"):
            subset.select_subset([{"pdb_id": "t1", "tasks": "monomer_protein"}], 1.0)
        with self.assertRaisesRegex(ValueError, "invalid tokens"):
            subset.select_subset([{"pdb_id": "t1", "tasks": "monomer_protein", "tokens": "abc"}], 1.0)

    def test_subset_main_cleans_part_on_replace_failure(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = root / "manifest.csv"
            manifest.write_text("pdb_id,tasks,tokens\nt1,monomer_protein,100\n", encoding="utf-8")
            out_path = root / "sub.txt"
            with mock.patch.object(subset.os, "replace", side_effect=OSError("replace failed")):
                with self.assertRaises(OSError):
                    subset.main([str(manifest), f"--out={out_path}"])
            self.assertFalse((root / "sub.txt.part").exists())
            self.assertFalse(out_path.exists())


class PrepareHardeningTests(unittest.TestCase):
    def _import_prepare_with_stub_af3(self):
        fake_af3 = types.ModuleType("alphafold3")
        fake_structure = types.ModuleType("alphafold3.structure")
        fake_common = types.ModuleType("alphafold3.common")
        fake_fi = types.ModuleType("alphafold3.common.folding_input")
        fake_constants = types.ModuleType("alphafold3.constants")
        fake_ccd = types.ModuleType("alphafold3.constants.chemical_components")
        fake_af3.structure = fake_structure
        fake_common.folding_input = fake_fi
        fake_constants.chemical_components = fake_ccd
        mods = {
            "alphafold3": fake_af3,
            "alphafold3.structure": fake_structure,
            "alphafold3.common": fake_common,
            "alphafold3.common.folding_input": fake_fi,
            "alphafold3.constants": fake_constants,
            "alphafold3.constants.chemical_components": fake_ccd,
        }
        with mock.patch.dict(sys.modules, mods):
            sys.modules.pop("prepare", None)
            mod = importlib.import_module("prepare")
            return mod, fake_structure

    def test_upper_ids_renames_non_ascii_uppercase_chains(self):
        mod, fake_structure = self._import_prepare_with_stub_af3()
        renamed_maps = []

        class FakeStruc:
            def __init__(self, ids):
                self.group_by_chain = types.SimpleNamespace(chain_id=ids)
            def generate_bioassembly(self, _):
                return self
            def rename_chain_ids(self, mapping):
                renamed_maps.append(mapping)
                return self
            def to_mmcif(self):
                return "RENAMED_CIF"

        # Non-ASCII uppercase 'Ä' must be renamed, not treated as an ASCII A-Z AF3 chain ID.
        fake_structure.from_mmcif = lambda *a, **kw: FakeStruc(["A", "\u00c4"])
        self.assertEqual(mod.upper_ids("dummy"), "RENAMED_CIF")
        self.assertEqual(renamed_maps, [{"\u00c4": "B"}])

        # Pure ASCII uppercase stays None.
        fake_structure.from_mmcif = lambda *a, **kw: FakeStruc(["A", "B", "AA"])
        self.assertIsNone(mod.upper_ids("dummy"))

    def test_prepare_write_atomic_cleans_part_on_error(self):
        mod, _ = self._import_prepare_with_stub_af3()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "job.json"
            def boom(part):
                Path(part).write_text("{", encoding="utf-8")
                raise RuntimeError("boom")
            with self.assertRaises(RuntimeError):
                mod._write_atomic(str(out), boom)
            self.assertFalse(Path(str(out) + ".part").exists())


class OstWorkerHardeningTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, "fork"), "ost_worker uses POSIX fork")
    def test_nonzero_multiple_of_256_exit_code_does_not_become_zero(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            action = root / "ost-dummy"
            action.write_text("import sys\nsys.exit(int(sys.argv[1]))\n", encoding="utf-8")
            r_in, w_in = os.pipe()
            r_out, w_out = os.pipe()
            os.set_inheritable(r_in, True)
            os.set_inheritable(w_out, True)
            env = dict(os.environ, OST_EXEC_DIR=str(root))
            worker_path = Path(__file__).resolve().parent / "ost_worker.py"
            proc = subprocess.Popen(
                [sys.executable, str(worker_path), "dummy", str(r_in), str(w_out)],
                pass_fds=(r_in, w_out),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            os.close(r_in)
            os.close(w_out)
            try:
                with os.fdopen(w_in, "w") as fin, os.fdopen(r_out, "r") as fout:
                    for code, expected in ((0, 0), (3, 3), (256, 1), (512, 1)):
                        fin.write(json.dumps({"argv": [str(code)]}) + "\n")
                        fin.flush()
                        reply = json.loads(fout.readline())
                        self.assertEqual(reply["rc"], expected, f"SystemExit({code}) mapped wrong")
                self.assertEqual(proc.wait(timeout=10), 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    unittest.main(verbosity=2)
