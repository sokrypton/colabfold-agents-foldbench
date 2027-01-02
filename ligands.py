#!/usr/bin/env python3
"""Small molecules: a mode or a build against its reference, from scored runs (score.py). DockQ does not cover them.

    python3 ligands.py [--subset=<file>] [--different-seeds | --all-samples] <reference run>[,<run>...]:<mode run>[,<run>...] [...]

Use --all-samples for the rounds' second ligand comparison. Match every scored reference sample by
seed and sample number, keeping samples together when resampling targets. Requires paired seeds and saved tables.

Use --joint=<trusted FoldBench v1.1 checkout> to rescore both sides from the selected structures,
with optional --truth=<reference directory> and --ost=<bin directory>. Without --joint the
comparison uses the historical independent assignments from the original kit's tables.

By default, compare the ligands of the top-ranked sample of each target:

  success    the change in the share placed correctly (FoldBench's rule: RMSD below 2 A and lDDT-PLI above 0.8), in points
  lDDT-PLI   the change in its mean

with 95% intervals from 20,000 resamples of the targets. There are only 31 such targets, so the intervals are wide: use six
seeds or more. There is no pass or fail here. An interval entirely below zero is a loss to look into.

With --different-seeds, each ligand scored by at least one reference seed counts once. Success uses all seeds on each side,
so a missing verdict counts as a miss on either side. Mean lDDT-PLI uses available scores and requires one on each side."""
import argparse
import csv
import math
import os
import sys

import numpy as np

if __package__:
    from . import compare, pool
    from .foldbench_eval import sample_id, top_samples
else:
    import compare
    import pool
    from foldbench_eval import sample_id, top_samples


def success(v):
    # FoldBench v1.1 determines success jointly. Its separate RMSD and lDDT-PLI
    # summaries may still favor different copies of the ligand.
    return bool(v[2]) if len(v) == 3 else v[0] < 2 and v[1] > 0.8


def top(run, wanted=None):
    """(target, chain, chain, ligand) -> (RMSD, lDDT-PLI) in the sample ranked first of the target"""
    return _scores(run, wanted, False)


def all_samples(run, wanted=None):
    return _scores(run, wanted, True)


def _scores(run, wanted, every):
    """Check required columns for every row in the requested targets before filtering by prediction or sample."""
    with open(os.path.join(run, "eval/run/prediction_reference.csv"), newline="") as f:
        rows = pool.selected(csv.DictReader(f), wanted)
        if every:
            selected = {}
            for r in rows:
                selected.setdefault(r["pdb_id"], set()).add(sample_id(r))
        else:
            best, _ = top_samples(rows)
            selected = {target: {sample} for target, sample in best.items()}
    seen = {}
    path = os.path.join(run, "eval/run/raw/interface_protein_ligand_ost.csv")
    with open(path, newline="") as f:
        raw = csv.DictReader(f)
        if "ligand_success" in (raw.fieldnames or []):
            raise ValueError(f"{run}: joint success column in a legacy comparison. Use --joint for both sides.")
        for r in pool.selected(raw, wanted):
            # DictReader pads a truncated row with None. Dropping it as unscored
            # can remove a reference success from the comparison denominator.
            for field in ("native_chain_id_1", "native_chain_id_2", "ligand_id", "seed", "sample", "rmsd", "lddt-pli"):
                if r.get(field) is None:
                    raise ValueError(f"{path}:{raw.line_num}: missing {field} field")
            if r["pdb_id"] not in selected: continue
            sample = sample_id(r)
            if sample not in selected[r["pdb_id"]]: continue
            try: v = float(r["rmsd"]), float(r["lddt-pli"])
            except (TypeError, ValueError): v = None
            if v is not None and not (all(map(math.isfinite, v)) and v[0] >= 0 and 0 <= v[1] <= 1):
                v = None
            k = (r["pdb_id"], r["native_chain_id_1"], r["native_chain_id_2"], r["ligand_id"])
            if every:
                k += sample
            if k in seen and seen[k] != v:
                raise ValueError(f"{run}: conflicting ligand scores for {k} in sample {sample}")
            seen[k] = v
    return {k: v for k, v in seen.items() if v is not None}


def compare_pair(spec, ref, mode, wanted, different=False, read=top):
    mode = compare.match(spec, ref, mode, wanted, different)
    A, B = ([read(run, wanted) for run in runs] for runs in (ref, mode))
    # A site can have a joint verdict even if a separate one-to-one assignment
    # leaves it without lDDT-PLI. Only exclude it from the mean of that metric.
    _, share, both, judged, extra, missing, rates = compare.rows(A, B, success, lambda _: 0., different)
    def scored(side):
        return [{k: v for k, v in run.items() if v[1] is not None} for run in side]
    pli = compare.rows(scored(A), scored(B), success, lambda v: v[1], different)[0]
    if not both:
        sys.exit(f"{spec}: no ligand scored in both")
    print(f"{os.path.basename(os.path.normpath(mode[0]))}: {len(ref)} seeds{f' against {len(mode)}' if different else ''}, {len(share)} targets; "
          f"success {rates[0]:.1f}% in the reference, {rates[1]:.1f}% in the mode"
          + compare.absent(both, judged, extra, missing, "correct"))
    if read is all_samples:
        print(f"  all samples: {both} of {judged} reference ligand samples paired")
    if not different:
        # A gain and a loss on the same target cancel in every bootstrap draw.
        gained = lost = 0
        for a, b in zip(A, B):
            for k, v in a.items():
                before, after = success(v), k in b and success(b[k])
                gained += after and not before
                lost += before and not after
        print(f"  successes gained: {gained}, lost: {lost}")
    for name, x, form in (("success", share, "+.1f"), ("lDDT-PLI", pli, "+.4f")):
        if not x[:, 0].sum():
            print(f"  {name:9s} no paired scores")
            continue
        lo, hi = compare.interval(x, np.random.default_rng(0))
        if name == "success" and 0 < abs(hi) < 0.05:
            form = "+.4g"
        # R10 and R13 need the unrounded upper limit near zero.
        upper = f"{hi:{form}}"
        if name == "success" and min(abs(lo), abs(hi)) < 0.05:
            upper = f"{float(hi):+}"
        print(f"  {name:9s} {x[:, 1].sum() / x[:, 0].sum():{form}}  95% [{lo:{form}}, {upper}]" + ("  a loss" if hi < 0 else ""))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    try:
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("--all-samples", action="store_true")
        parser.add_argument("--joint", metavar="CHECKOUT")
        parser.add_argument("--ost")
        parser.add_argument("--truth")
        opts, rest = parser.parse_known_args()
        specs, wanted, different = compare.options(rest)
        if opts.all_samples and (different or opts.joint is not None):
            raise ValueError("--all-samples requires paired seeds and cannot be combined with --joint")
        pairs = pool.checked_pairs(specs, wanted, not different)
        if opts.joint is not None:
            if not opts.joint.strip():
                raise ValueError("--joint needs a trusted FoldBench v1.1 checkout")
            if __package__:
                from .ligand_pairs import Joint
            else:
                from ligand_pairs import Joint
            root = os.path.dirname(os.path.abspath(__file__))
            read = Joint(opts.joint, opts.truth or os.path.join(root, "data", "structures"),
                         opts.ost or os.path.join(root, "scorer", "ost", "bin")).top
            print("Ligand success from FoldBench v1.1, same reference and predicted copy")
        else:
            if opts.ost is not None or opts.truth is not None:
                raise ValueError("--ost and --truth require --joint")
            read = all_samples if opts.all_samples else top
            print("Legacy ligand scores. RMSD and lDDT-PLI may refer to different copies. "
                  "Use --joint for a same-copy comparison.", file=sys.stderr)
        for args in pairs:
            compare_pair(*args, different=different, read=read)
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
