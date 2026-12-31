"""A completed score must describe the current predictions and target list."""
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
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
        marker.parent.mkdir(exist_ok=True)
        marker.write_text("ready")
        meta = folder / "run.json"
        before = meta.read_bytes()
        submit("T1\n", 0, commit="later checkout")
        self.assertEqual(meta.read_bytes(), before)
        self.assertEqual(marker.read_text(), "ready")
        submit("T2\nT2\n", 0)
        self.assertEqual(marker.read_text(), "")
        self.assertEqual(json.loads(meta.read_text()), {**json.loads(before), "targets": ["T1", "T2"]})
        marker.write_text("ready")
        before = meta.read_bytes()
        submit("T3\n", f"{subset}: targets absent from manifest.csv: ['T3']")
        self.assertEqual(meta.read_bytes(), before)
        self.assertEqual(marker.read_text(), "ready")
        (folder / "pred/T1/T1.cif").unlink()
        submit("T1\nT2\n", 1)
        self.assertEqual(json.loads(meta.read_text()), json.loads(before))
        self.assertEqual(marker.read_text(), "")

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
        print("Error: unreadable")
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
                 mock.patch.dict("os.environ", {"CRASH": crash}), mock.patch("sys.stdout", new=io.StringIO()), \
                 self.assertRaises(SystemExit) as stop:
                run.main(args)
            self.assertEqual(stop.exception.code, 1)
            with (folder / "status.csv").open(newline="") as f:
                self.assertEqual([(r["pdb_id"], r["exit"]) for r in csv.DictReader(f)],
                                 [("T1", "0"), ("T2", "1"), ("T3", "0"), ("T4", "0")])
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

    def test_batch_timeout_holds_with_output_or_a_closed_stdout(self):
        # A stand-in cf-af3 whose --batch never finishes a target: it prints progress every 0.22 s, or closes stdout and stays up.
        binary = self.root / "cf-af3"
        binary.write_text(f"""#!{sys.executable}
import os, sys, time
a = sys.argv[1:]
if any(x.startswith("--batch=") for x in a):
    end = time.monotonic() + 30
    if os.environ.get("HANG") == "close":
        os.close(1)
    while time.monotonic() < end:
        if os.environ.get("HANG") == "chatty":
            print("  step", flush=True)
        time.sleep(0.22)
    sys.exit(0)
out = next(x[6:] for x in a if x.startswith("--out="))
open(out, "w").write("fold")
print("mean pLDDT 90  -> " + out)
""")
        binary.chmod(0o755)
        (self.root / "inputs").mkdir()
        (self.root / "manifest.csv").write_text("pdb_id,tokens\nT1,10\nT2,20\n")
        subset = self.root / "subset.txt"
        subset.write_text("T1\nT2\n")
        for hang in ("chatty", "close"):
            folder = self.root / hang
            out = io.StringIO()
            start = time.monotonic()
            with mock.patch.object(run, "_sh", return_value=None), mock.patch.object(run, "_gpu", return_value=None), \
                 mock.patch.dict("os.environ", {"HANG": hang}), mock.patch("sys.stdout", new=out), \
                 self.assertRaises(SystemExit) as stop:
                run.main([f"--data={self.root}", f"--subset={subset}", f"--run={folder}", f"--binary={binary}", "--model=x",
                          "--timeout=1"])
            self.assertLess(time.monotonic() - start, 10, hang)
            self.assertEqual(stop.exception.code, 0, out.getvalue())
            self.assertIn("no target finished in 1 s", out.getvalue())
            with (folder / "status.csv").open(newline="") as f:
                self.assertEqual([(r["pdb_id"], r["exit"]) for r in csv.DictReader(f)], [("T1", "0"), ("T2", "0")])


if __name__ == "__main__":
    unittest.main()
