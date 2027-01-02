#!/usr/bin/env python3
"""Is a loss of accuracy made in the trunk or after it? Compare distograms.

    python3 distogram.py --data=data --model=openbind0 --ref="/path/cf-af3 --no-fp8" \\
            --arm="/path/cf-af3 --fp8" --arm="/path/other/cf-af3 --fp8 --approx"

The distogram is read off the trunk's pair representation, before diffusion starts. So it shows the trunk's error alone, without
the sampler's noise, and it does not care which of two equivalent chains a copy lands on, as structures do.

Each --arm (and --ref) is a cf-af3 binary followed by its flags. Every one folds the same targets with the same seed, and the
distance to the reference is the total variation distance (half the summed absolute difference of the bin probabilities),
averaged over all token pairs: 0 = the same, 1 = nothing in common. The reference is also folded with a second seed: that distance
is the model's own spread, the scale to read the arms against.

Reading it, for a mode whose FoldBench score fell:
  "same", or next to nothing       look after the trunk first: at diffusion, then at confidence and ranking
  about as far as a mode of the same model on the same card that passed      the trunk is an unlikely cause
  much further than that           look in the trunk first; undo its parts one at a time and watch the distance
Even equal maps do not clear the trunk for certain. The distogram reads the pair representation alone, both directions of a pair added:
a change in the single representation does not show, nor one that cancels between i,j and j,i. To settle it, compare both saved
embeddings of one affected target (--save-embeddings, a whole fold, one seed).
It measures how much the trunk CHANGED, not how much worse it became. Modes that pass FoldBench can sit as far from the reference as
another seed does, or further. So it says WHERE to look, never whether a change is acceptable: that is DockQ against experiment
(score.py, compare.py).

Every arm is compared with the reference only: two arms at the same distance from it can still differ from each other. To compare two
builds directly, make one of them the reference. A change after the trunk alone must then read "same" for every target.

Use whole folds, as here (2 diffusion steps are enough): --embeddings-only runs other kernels in some builds. All the targets,
not a few: some jump between two answers. NumPy is the only requirement, and
about 12 GB of temporary space (TMPDIR says where): the reference's maps and those of the arm being folded.
"""
import argparse
import csv
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile

import numpy as np

# 19 of the kit's 150 targets, small to large
TARGETS = ("7yf2 8h63 8d9z 8qrt 8sao 8bvf 8iqa 9bt4 8ivx 8vyl 8fxv 7yzt 8v52 7z2m 8q1k 8x5v 7txy 8w8l 8jgg").split()


def show(x):
    """`same` only for an exact match; a small distance is never printed as 0.00000"""
    return "same" if x == 0 else f"{x:.5f}" if x >= 1e-4 else f"{x:.1e}"


def distance(a, b):
    if a.shape != b.shape:
        raise ValueError(f"distograms of different shapes: {a.shape} and {b.shape}")
    if a.ndim != 3 or a.shape[0] != a.shape[1] or min(a.shape) == 0:
        raise ValueError(f"expected a nonempty square distogram, got {a.shape}")
    total = 0.0
    work = np.empty_like(a[:64], dtype=np.float64, subok=False, order="C")
    for i in range(0, len(a), 64):
        block = work[:len(a) - i]
        np.subtract(a[i:i + 64], b[i:i + 64], dtype=np.float64, out=block)
        np.abs(block, out=block)
        total += block.sum()
        if not math.isfinite(total):
            raise ValueError(f"nonfinite distance in rows {i} to {i + len(block) - 1}")
    return float(0.5 * total / (a.size // a.shape[-1]))


def summary(values, base):
    """Geometric mean of values/base over the targets, with a 95% interval (normal, on the logarithms)."""
    q = [math.log(values[t] / base[t]) for t in values if t in base and values[t] > 0 and base[t] > 0]
    if len(q) < 2:
        return None
    m = sum(q) / len(q)
    s = 1.96 * math.sqrt(sum((x - m) ** 2 for x in q) / (len(q) - 1) / len(q))
    return math.exp(m), math.exp(m - s), math.exp(m + s), len(q)


def close_maps(maps):
    for a in maps.values():
        mm = getattr(a, "_mmap", None)
        if mm is not None:
            mm.close()
    maps.clear()


def fold(command, args, seed, folder):
    binary, *flags = shlex.split(command)
    binary = os.path.abspath(os.path.expanduser(binary))
    jobs = os.path.join(folder, "jobs.txt")
    with open(jobs, "w") as f:
        for t in args.targets:
            job = os.path.join(args.data, "inputs", f"{t}-assembly1.json")
            f.write(f"{os.path.join(folder, t)}.cif --job={job}\n")
    cmd = [binary, f"--model={args.model}", f"--batch={jobs}", *shlex.split(args.settings), f"--seed={seed}", "--save-distogram", *flags]
    r = subprocess.run(cmd, cwd=os.path.dirname(binary), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    paths = {t: os.path.join(folder, f"{t}_distogram.npy") for t in args.targets}
    missing = [t for t in args.targets if not os.path.isfile(paths[t])]
    if r.returncode or missing:
        print(f"exit {r.returncode}, {len(args.targets) - len(missing)} of {len(args.targets)} distograms: {shlex.join(cmd)}\n" + r.stdout[-1500:], file=sys.stderr)
        if missing:
            print("Missing distograms for " + ", ".join(missing), file=sys.stderr)
        sys.exit(1)
    out = {}
    try:
        for t in args.targets:
            try:
                out[t] = np.load(paths[t], mmap_mode="r")
            except (OSError, ValueError, EOFError) as exc:
                close_maps(out)
                print(f"failed to load distogram for {t} ({paths[t]}): {exc}\n" + r.stdout[-1500:], file=sys.stderr)
                sys.exit(1)
    except BaseException:
        close_maps(out)
        raise
    again = sum("accumulators overflowed" in line for line in r.stdout.splitlines())
    if again:
        print(f"WARNING: {again} of {len(args.targets)} folds went out of range and were run again with wider sums "
              f"(slower, and not the arithmetic you asked for): {shlex.join(cmd)}", file=sys.stderr)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="the kit's data folder (get_inputs.py)")
    ap.add_argument("--model", default="openbind0")
    ap.add_argument("--ref", required=True, help="'<cf-af3> <flags>' that the others are held to, normally 16-bit without --approx")
    ap.add_argument("--arm", action="append", required=True, help="'<cf-af3> <flags>', repeatable; ratios are against the first")
    ap.add_argument("--settings", default="--recycles=10 --steps=2 --samples=1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--targets", default=",".join(TARGETS), type=lambda s: [t for t in s.split(",") if t])
    ap.add_argument("--csv", help="write the distances here")
    args = ap.parse_args(argv)
    if (not args.targets or len(set(args.targets)) != len(args.targets) or
            any(any(c.isspace() for c in t) for t in args.targets)):
        ap.error("--targets needs at least one target with no duplicates or whitespace")
    for label, option, need_cmd in (("--settings", args.settings, False), ("--ref", args.ref, True),
                                    *(("--arm", arm, True) for arm in args.arm)):
        try:
            tokens = shlex.split(option)
        except ValueError as exc:
            ap.error(f"invalid {label}: {exc}")
        if need_cmd and not tokens:
            ap.error(f"{label} needs a command")
        if any(flag.split("=", 1)[0] in ("--seed", "--seeds") for flag in tokens):
            ap.error("set --seed on distogram.py so each comparison uses the requested seed")
    args.data = os.path.abspath(args.data)
    names, rows = [], []
    with tempfile.TemporaryDirectory(prefix="distogram-") as tmp:
        def run(name, command, seed):
            d = tempfile.mkdtemp(dir=tmp)
            print(f"folding: {name}", flush=True)
            return fold(command, args, seed, d), d
        ref = {}
        try:
            ref, _ = run("reference", args.ref, args.seed)
            for name, command, seed in [("reference, other seed", args.ref, args.seed + 1)] + [(a, a, args.seed) for a in args.arm]:
                got, folder = run(name, command, seed)
                try:
                    distances = {}
                    for t in args.targets:
                        try:
                            distances[t] = distance(got[t], ref[t])
                        except ValueError as exc:
                            ap.error(f"{name}, {t}: {exc}")
                    names.append(name); rows.append(distances)
                finally:
                    close_maps(got)
                shutil.rmtree(folder)               # (compared: only the reference's maps are kept)
        finally:
            close_maps(ref)
    print(f"\n{'target':8} " + " ".join(f"{('seed' if i == 0 else 'arm ' + str(i)):>9}" for i in range(len(names))))
    for t in args.targets:
        print(f"{t:8} " + " ".join(f"{show(r[t]):>9}" if t in r else f"{'-':>9}" for r in rows))
    print("\ndistance to the reference")
    for i, (name, r) in enumerate(zip(names, rows)):
        v = sorted(r.values()); same = sum(x == 0 for x in v)
        line = f"  {name}: mean {show(sum(v) / len(v))}, median {show(float(np.median(v)))} over {len(v)} targets" + (f" ({same} identical)" if same else "")
        if i > 1:
            s = summary(r, rows[1])
            if s:
                line += f"; x{s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}] of the first arm's (geometric mean, {s[3]} targets where both differ)"
        print(line)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["pdb_id", *names])
            for t in args.targets:
                w.writerow([t, *(r.get(t, "") for r in rows)])


if __name__ == "__main__":
    main()
