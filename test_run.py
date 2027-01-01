"""A completed score must describe the current predictions and target list."""
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

if __package__:
    from . import run
else:
    import run


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_failure_summary_falls_back_to_last_line(self):
        wrapper = "af3: the input's export failed"
        self.assertEqual(run._failure_summary("Error: unrelated stdout\n" + wrapper, wrapper), wrapper)
        stderr = "Error: earlier\nother failure\n"
        self.assertEqual(run._failure_summary(stderr, stderr), "other failure")
        self.assertEqual(run._failure_summary("", ""), "")

    def test_gpu_uses_cuda_device_zero(self):
        def get_uuid(buf, device):
            buf.raw = bytes(range(16))
            return 0

        with mock.patch("ctypes.CDLL") as load, mock.patch.object(run, "_sh", return_value="Card, 8192 MiB") as query:
            driver = load.return_value
            driver.cuInit.return_value = driver.cuDeviceGet.return_value = 0
            driver.cuDeviceGetUuid_v2.side_effect = get_uuid
            self.assertEqual(run._gpu("."), "Card, 8192 MiB")
            self.assertEqual(driver.cuDeviceGet.call_args.args[1], 0)
            self.assertEqual(query.call_args.args[-1], "GPU-00010203-0405-0607-0809-0a0b0c0d0e0f")

            query.reset_mock()
            driver.cuDeviceGet.return_value = 100
            self.assertIsNone(run._gpu("."))
            load.side_effect = OSError
            self.assertIsNone(run._gpu("."))
            query.assert_not_called()

    def test_gpu_without_a_matching_physical_card(self):
        def get_name(buf, size, device):
            buf.value = b"Example MIG"
            return 0

        def get_memory(total, device):
            total[0] = 10 * 1024**3
            return 0

        with mock.patch("ctypes.CDLL") as load, mock.patch.object(run, "_sh", return_value=None):
            driver = load.return_value
            driver.cuInit.return_value = driver.cuDeviceGet.return_value = 0
            driver.cuDeviceGetUuid_v2.return_value = 0
            driver.cuDeviceGetName.side_effect = get_name
            driver.cuDeviceTotalMem_v2.side_effect = get_memory
            self.assertEqual(run._gpu("."), "Example MIG, 10240 MiB")

    def test_rebuild_during_a_fold_stops_the_run(self):
        folder = self.root / "folds"
        binary = self.root / "cf-af3"
        binary.write_text("A")
        subset = self.root / "subset.txt"
        subset.write_text("T1\nT2\n")
        (self.root / "manifest.csv").write_text("pdb_id,tokens\nT1,10\nT2,20\n")
        args = [f"--data={self.root}", f"--subset={subset}", f"--run={folder}", f"--binary={binary}", "--model=x", "--no-batch"]

        def rebuild(cmd, **kwargs):
            out = Path(next(arg[6:] for arg in cmd if arg.startswith("--out=")))
            out.write_text("fold")
            new = self.root / "new"
            new.write_text("B")
            new.replace(binary)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(run, "_sh", return_value=None), mock.patch.object(run, "_gpu", return_value=None), \
             mock.patch.object(run.subprocess, "run", side_effect=rebuild) as fold, \
             self.assertRaisesRegex(SystemExit, "binary changed"):
            run.main(args)
        fold.assert_called_once()
        with (folder / "status.csv").open(newline="") as f:
            self.assertEqual([(r["pdb_id"], r["exit"]) for r in csv.DictReader(f)], [("T1", "binary-changed")])

    def test_qk16_mode_is_part_of_the_run(self):
        folder = self.root / "folds"
        binary = self.root / "cf-af3"
        binary.write_text("fixture")
        subset = self.root / "subset.txt"
        subset.write_text("T1\n")
        (self.root / "manifest.csv").write_text("pdb_id,tokens\nT1,10\n")
        pred = folder / "pred/T1"
        pred.mkdir(parents=True)
        (pred / "T1.cif").write_text("fold")
        args = [f"--data={self.root}", f"--subset={subset}", f"--run={folder}", f"--binary={binary}", "--model=x", "--no-batch"]
        with mock.patch.object(run, "_sh", return_value=None), mock.patch.object(run, "_gpu", return_value=None), \
             mock.patch.object(run.subprocess, "run") as fold, mock.patch("sys.stdout", new=io.StringIO()):
            with mock.patch.dict("os.environ", {"FG2R_QK16": "0"}), self.assertRaises(SystemExit) as stop:
                run.main(args)
            self.assertEqual(stop.exception.code, 0)
            meta = folder / "run.json"
            before = meta.read_bytes()
            self.assertEqual(json.loads(before)["env"]["FG2R_QK16"], "0")
            with mock.patch.dict("os.environ", {"FG2R_QK16": "1"}), self.assertRaisesRegex(SystemExit, "different env"):
                run.main(args)
            self.assertEqual(meta.read_bytes(), before)
            fold.assert_not_called()

    def test_retry_or_extension_invalidates_the_old_evaluation(self):
        folder = self.root / "folds"
        binary = self.root / "cf-af3"
        binary.write_text("fixture")
        subset = self.root / "subset.txt"
        (self.root / "manifest.csv").write_text("pdb_id,tokens\nT1,10\nT2,20\n")
        for target in ("T1", "T2"):
            pred = folder / "pred" / target
            pred.mkdir(parents=True)
            (pred / (target + ".cif")).write_text("fold")
        args = [f"--data={self.root}", f"--subset={subset}", f"--run={folder}", f"--binary={binary}", "--model=x", "--no-batch"]
        marker = folder / "eval/lookup.txt"

        def submit(targets, expected, commit=None):
            subset.write_text(targets)
            with mock.patch.object(run, "_sh", return_value=commit), mock.patch.object(run, "_gpu", return_value=None), \
                 mock.patch.object(run.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", "")), \
                 mock.patch("sys.stdout", new=io.StringIO()), self.assertRaises(SystemExit) as stop:
                run.main(args)
            self.assertEqual(stop.exception.code, expected)

        submit("T1\n", 0, commit="original")
        screen = folder / "screen/eval/lookup.txt"
        screen.parent.mkdir(parents=True)
        screen.write_text("ready")
        marker.parent.mkdir(exist_ok=True)
        marker.write_text("ready")
        meta = folder / "run.json"
        before = meta.read_bytes()
        submit("T1\n", 0, commit="later checkout")
        self.assertEqual(screen.read_text(), "ready")
        self.assertEqual(meta.read_bytes(), before)
        self.assertEqual(marker.read_text(), "ready")
        submit("T2\nT2\n", 0)
        self.assertEqual(screen.read_text(), "")
        self.assertEqual(marker.read_text(), "")
        self.assertEqual(json.loads(meta.read_text()), {**json.loads(before), "targets": ["T1", "T2"]})
        marker.write_text("ready")
        before = meta.read_bytes()
        submit("T3\n", f"{subset}: targets absent from manifest.csv: ['T3']")
        self.assertEqual(meta.read_bytes(), before)
        self.assertEqual(marker.read_text(), "ready")
        (folder / "pred/T1/T1.cif").unlink()
        screen.write_text("ready")
        submit("T1\nT2\n", 1)
        self.assertEqual(screen.read_text(), "")
        self.assertEqual(json.loads(meta.read_text()), json.loads(before))
        self.assertEqual(marker.read_text(), "")

    def test_batch_timeout_with_progress_lines_or_closed_output(self):
        # Neither progress lines nor EOF mean the process finished the target.
        binary = self.root / "cf-af3"
        binary.write_text(f"""#!{sys.executable}
import os, sys, time
from pathlib import Path
batch = next((a[8:] for a in sys.argv if a.startswith("--batch=")), None)
if batch:
    out = Path(Path(batch).read_text().split()[0])
    if "--verbose" in sys.argv:
        for i in range(25):
            print(i, flush=True)
            time.sleep(0.1)
    else:
        os.close(1)
        os.close(2)
        time.sleep(2.5)
    out.write_text("late")
else:
    Path(next(a[6:] for a in sys.argv if a.startswith("--out="))).write_text("retry")
""")
        binary.chmod(0o755)
        (self.root / "manifest.csv").write_text("pdb_id,tokens\nT1,10\n")
        subset = self.root / "subset.txt"
        subset.write_text("T1\n")
        for mode in ("verbose", "closed"):
            folder = self.root / mode
            with self.subTest(mode=mode):
                with mock.patch.object(run, "_sh", return_value=None), \
                     mock.patch.object(run, "_gpu", return_value=None), mock.patch("sys.stdout", new=io.StringIO()) as log, \
                     self.assertRaises(SystemExit) as stop:
                    run.main([f"--data={self.root}", f"--subset={subset}", f"--run={folder}", f"--binary={binary}",
                              "--model=x", "--timeout=1", "--", f"--{mode}"])
                self.assertEqual(stop.exception.code, 0)
                self.assertIn("no target finished" if mode == "verbose" else "process did not exit", log.getvalue())
                self.assertEqual((folder / "pred/T1/T1.cif").read_text(), "retry")

    def test_batch_folds_in_one_process_and_retries_the_rest_alone(self):
        # A stand-in cf-af3: in --batch, T2's line fails and, with CRASH set, the process dies at T3.
        binary = self.root / "cf-af3"
        calls = self.root / "calls"
        binary.write_text(f"""#!{sys.executable}
import os, sys
a = sys.argv[1:]
open({str(calls)!r}, "a").write(" ".join(a) + "\\n")
def fold(out):
    if os.environ.get("QUIET"):
        open(out, "w").write("fold")
        return True
    if out.endswith("T2.cif"):
        print("Error: short write to scratch/model.bin", file=sys.stderr)
        print("af3: the input scratch/model.idx was removed before it was read" if os.environ.get("CRASH")
              else "af3: the input's export failed", file=sys.stderr)
        return False
    open(out[:-4] + "_sample0.cif", "w").write("s")
    open(out, "w").write("fold")
    print("  seed 1 sample 0: -> " + out[:-4] + "_sample0.cif")
    print("mean pLDDT 90  -> " + out)
    print("fold 1: total 1 ms")
    return True
batch = [x[8:] for x in a if x.startswith("--batch=")]
if batch:
    ok = True
    for line in open(batch[0]):
        if os.environ.get("CRASH") and line.split()[0].endswith("T3.cif"):
            sys.stdout.flush()
            os._exit(139)
        ok &= fold(line.split()[0])
        sys.stdout.flush()
    sys.exit(0 if ok else 1)
sys.exit(0 if fold(next(x[6:] for x in a if x.startswith("--out="))) else 1)
""")
        binary.chmod(0o755)
        (self.root / "inputs").mkdir()
        (self.root / "manifest.csv").write_text("pdb_id,tokens\nT1,10\nT2,20\nT3,30\nT4,40\n")
        subset = self.root / "subset.txt"
        subset.write_text("T1\nT2\nT3\nT4\n")
        for crash in ("", "1"):
            folder = self.root / f"folds{crash}"
            calls.write_text("")
            args = [f"--data={self.root}", f"--subset={subset}", f"--run={folder}", f"--binary={binary}", "--model=x",
                    "--seeds=7", "--", "--fp8"]
            with mock.patch.object(run, "_sh", return_value=None), mock.patch.object(run, "_gpu", return_value=None), \
                 mock.patch.dict("os.environ", {"CRASH": crash}), mock.patch("sys.stdout", new=io.StringIO()) as output, \
                 self.assertRaises(SystemExit) as stop:
                run.main(args)
            self.assertEqual(stop.exception.code, 1)
            with (folder / "status.csv").open(newline="") as f:
                self.assertEqual([(r["pdb_id"], r["exit"]) for r in csv.DictReader(f)],
                                 [("T1", "0"), ("T2", "1"), ("T3", "0"), ("T4", "0")])
            self.assertIn("Error: short write to scratch/model.bin", output.getvalue())
            log = (folder / "pred/T2/fold.log").read_text()
            self.assertIn("Error: short write", log)
            self.assertIn("was removed" if crash else "export failed", log)
            made = calls.read_text().splitlines()
            # (the batch keeps the flags' order of a single fold: settings, seeds, then the extra flags)
            self.assertTrue(made[0].startswith("--model=x --recycles=10 --samples=5 --steps=200 --seeds=7 --fp8 --batch="))
            alone = ["T2"] + (["T3", "T4"] if crash else [])
            self.assertEqual([c.split("--job=")[1].split()[0][-7:-5] for c in made[1:]], alone)
            self.assertIn("-> ", (folder / "pred/T1/fold.log").read_text())
            self.assertTrue(json.loads((folder / "run.json").read_text())["batch"])

        # A build whose log run.py cannot read: an exit of 0 still means every line folded, so nothing is folded twice.
        folder = self.root / "quiet"
        calls.write_text("")
        subset.write_text("T1\nT3\n")
        with mock.patch.object(run, "_sh", return_value=None), mock.patch.object(run, "_gpu", return_value=None), \
             mock.patch.dict("os.environ", {"QUIET": "1", "CRASH": ""}), mock.patch("sys.stdout", new=io.StringIO()), \
             self.assertRaises(SystemExit) as stop:
            run.main([f"--data={self.root}", f"--subset={subset}", f"--run={folder}", f"--binary={binary}", "--model=x"])
        self.assertEqual(stop.exception.code, 0)
        self.assertEqual(len(calls.read_text().splitlines()), 1)
        self.assertIn("batch.log", (folder / "pred/T3/fold.log").read_text())


if __name__ == "__main__":
    unittest.main()
