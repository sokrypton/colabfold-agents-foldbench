#!/usr/bin/env python3
"""Two accuracy limits for a mode or a build against its reference, from scored runs (score.py), paired by seed.

    python3 compare.py [--subset=<file>] <reference run>[,<run>...]:<mode run>[,<run>...] [...]

One pair of lists a model, one run folder a seed, the same seeds on each side in any order. For each model, over the interfaces of the
top-ranked sample (interfaces of protein with protein, antibody, peptide, DNA and RNA):

  mean DockQ         the change, and its 95% interval; within the limit when the whole interval is above -0.02
  share acceptable   the change in the share with DockQ >= 0.23, in points; within the limit when the whole interval is above -2

The interval is a paired bootstrap: 20,000 resamples of the targets, all seeds of a target together. The interfaces judged are
those the reference scored: one the mode has no score for counts as not acceptable, and is left out of the mean; one only the
mode scored is left out. Both counts are printed.
The two sides must have been asked for the same targets. To compare fewer, as after a run of subset-smoke.txt, name the list
with --subset: both sides are held to it, and a target of the list without a score still counts against the mode.
With --different-seeds the two sides may use different seeds and different numbers of them. For each interface scored by at
least one reference seed, the share at 0.23 or better counts all seeds on each side. A missing score counts as a miss on
either side. Mean DockQ uses the available scores and requires at least one on each side. Targets are resampled as above.
It is less precise than the same seeds on both sides, so use it when the reference cannot be folded again.
Exit status 0 when every model is within both limits. ligands.py compares small molecules, which DockQ does not cover."""
import os
import sys

import numpy as np

if __package__:
    from . import pool
else:
    import pool

DRAWS, CHUNK = 20000, 1000


def interval(rows, rng):
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 2 or len(rows) == 0:
        raise ValueError("expected a non-empty (n, 2) array for bootstrap interval")
    if not np.all(np.isfinite(rows)):
        raise ValueError("non-finite values in bootstrap interval rows")
    s = np.concatenate([rows[rng.integers(len(rows), size=(CHUNK, len(rows)))].sum(1) for _ in range(DRAWS // CHUNK)])
    s = s[s[:, 0] > 0]
    if len(s) == 0:
        raise ValueError("no positive-weight resamples for bootstrap interval")
    return np.percentile(s[:, 1] / s[:, 0], (2.5, 97.5))


def run_seeds(run, wanted):
    found = pool.seed_ids(run, wanted)
    if len(found) != 1:      # (the top sample is the best of all seeds in a folder: two seeds there would count as one)
        sys.exit(f"{run}: {len(found)} seeds identified, and a run folder here holds one")
    return found


FEW = 40      # targets, below which an interval says little about the limits


def compare(spec, wanted=None, different=False):
    return compare_pair(*pool.checked_pairs([spec], wanted, not different)[0], different=different)


def options(argv):
    """(pairs, targets, different): pool.py's arguments and --different-seeds"""
    args, different, rest = [], False, iter(argv)
    for a in rest:
        if a == "--subset":
            args.append(a)
            if (path := next(rest, None)) is not None:
                args.append(path)
        elif a == "--different-seeds":
            different = True
        else:
            args.append(a)
    return (*pool.arguments(args), different)


def match(spec, ref, mode, wanted, different):
    """the mode's runs, in the reference's order of seeds unless the sides have different ones"""
    seeds = [[run_seeds(r, wanted) for r in side] for side in (ref, mode)]
    for side, runs in zip(seeds, (ref, mode)):
        if len(set().union(*side)) != sum(map(len, side)):
            sys.exit(f"{spec}: a seed twice among {', '.join(runs)}")
    if different:
        print("  seeds: reference " + " ".join(map(str, sorted(set().union(*seeds[0])))) + "; mode " + " ".join(map(str, sorted(set().union(*seeds[1])))))
        return mode
    if sorted(map(sorted, seeds[0])) != sorted(map(sorted, seeds[1])):
        sys.exit(f"{spec}: the two sides have different seeds, {[sorted(s) for s in seeds[0]]} and {[sorted(s) for s in seeds[1]]}. "
                 "To compare them all the same, add --different-seeds")
    return [mode[seeds[1].index(s)] for s in seeds[0]]


def rows(A, B, hit, value, different):
    """(mean rows, share rows, interfaces in both, judged, only in the mode, missing, rates). The rows are one a target: how many, and
    the sum of the changes. missing: scores absent from some of the mode's seeds, for interfaces its other seeds have. rates: the share
    of hits on each side in percent, over the same interfaces as the share rows, so that their difference is the change.
    A, B: one {key: score} a run"""
    if different:
        a, b = ({k: [d[k] for d in side if k in d] for k in set().union(*side)} for side in (A, B))
        both, judged = sorted(a.keys() & b.keys()), sorted(a)
        change = {k: np.mean([value(v) for v in b[k]]) - np.mean([value(v) for v in a[k]]) for k in both}
        hits = {k: (sum(map(hit, a[k])) / len(A), sum(map(hit, b.get(k, ()))) / max(len(B), 1)) for k in judged}
        missing = sum(len(B) - len(b[k]) for k in both)
    else:
        a, b = ({k + (i,): v for i, d in enumerate(side) for k, v in d.items()} for side in (A, B))
        both, judged = sorted(a.keys() & b.keys()), sorted(a)
        change = {k: value(b[k]) - value(a[k]) for k in both}
        hits = {k: (int(hit(a[k])), int(k in b and hit(b[k]))) for k in judged}
        missing = 0      # (each seed is an entry of its own here, counted among those the mode has no score for)
    at = {t: i for i, t in enumerate(sorted({k[0] for k in judged}))}
    mean, share = np.zeros((len(at), 2)), np.zeros((len(at), 2))
    for k in both: mean[at[k[0]]] += (1, change[k])
    for k in judged: share[at[k[0]]] += (1, 100.0 * (hits[k][1] - hits[k][0]))
    rates = [100.0 * sum(h[i] for h in hits.values()) / max(len(hits), 1) for i in (0, 1)]
    return mean, share, len(both), len(judged), len(b.keys() - a.keys()), missing, rates


def absent(both, judged, extra, missing, what):
    """what to say of the scores that are not there"""
    return ((f", {judged - both} more the mode has no score for" if judged != both else "")
            + (f"; {missing} single-seed scores missing from the mode, counted as not {what}" if missing else "")
            + (f"; {extra} only the mode scored, left out" if extra else ""))


def compare_pair(spec, ref, mode, wanted, different=False):
    mode = match(spec, ref, mode, wanted, different)
    A, B = ([pool.top(run, wanted=wanted) for run in runs] for runs in (ref, mode))
    dockq, share, both, judged, extra, missing, _ = rows(A, B, lambda v: v >= pool.CUT, float, different)
    if not both:
        sys.exit(f"{spec}: no interface scored in both")
    unit = "interfaces, each the mean of its seeds" if different else "interface pairs"
    print(f"{os.path.basename(os.path.normpath(mode[0]))}: {len(ref)} seeds{f' against {len(mode)}' if different else ''}, {len(share)} targets, {both} {unit}"
          + absent(both, judged, extra, missing, "acceptable"))
    ok = True
    for name, x, limit, form in (("mean DockQ", dockq, -0.02, "+.4f"), ("share acceptable", share, -2.0, "+.2f")):
        lo, hi = interval(x, np.random.default_rng(0))
        good = lo > limit
        ok &= bool(good)
        print(f"  {name:17s} {x[:, 1].sum() / x[:, 0].sum():{form}}  95% [{lo:{form}}, {hi:{form}}]  "
              f"{'within' if good else 'NOT within'} the limit of {limit:g}")
    if len(share) < FEW:
        print(f"  Only {len(share)} targets: a look for breakage. The limits are meant for the full list, and a sound build can miss them here.")
    return ok


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    try:
        specs, wanted, different = options(sys.argv[1:])
        sys.exit(0 if all([compare_pair(*args, different=different) for args in pool.checked_pairs(specs, wanted, not different)]) else 1)
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
