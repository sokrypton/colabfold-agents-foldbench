#!/usr/bin/env python3
"""The accuracy rule for a named 8-bit or approximate mode: pooled over models, the paired change in the share of
acceptable interfaces (top-ranked sample, DockQ >= 0.23) must have its whole 95% interval above -2 points.

  python3 pool.py <default run>:<mode run> [<default run>:<mode run> ...]

One pair of scored run folders (score.py's) per model; a model run at several seeds, one folder a seed, is
<default>,<default>:<mode>,<mode>, its seeds' interfaces counted together and resampled with their target. The interval is a paired percentile bootstrap: 20,000 resamples
of the targets within each model, both runs of a pair on the same targets, the models then pooled over interfaces.

--subset=<file> (a list of targets, such as subset-smoke.txt) compares those targets alone, on both sides."""
import csv, json, math, os, sys
import numpy as np

if __package__:
    from .foldbench_eval import PENDING, integer_id, sample_id, top_samples
else:
    from foldbench_eval import PENDING, integer_id, sample_id, top_samples

FILES = ("interface_protein_protein_ost.csv", "interface_antibody_antigen_ost.csv", "interface_protein_peptide_ost.csv",
         "interface_protein_dna_dockqv2.csv", "interface_protein_rna_dockqv2.csv")
CUT, MARGIN, DRAWS = 0.23, -2.0, 20000


def same_lookup(runs):
    """Stop unless all runs were scored with the same interface lookup (foldbench_eval.py)"""
    found = {}
    for run in runs:
        path = os.path.join(run, "eval/lookup.txt")
        try:
            with open(path) as f:
                label = f.read().strip()
        except FileNotFoundError:
            label = None  # runs scored before lookup markers
            if os.path.isfile(os.path.join(run, "screen/eval/lookup.txt")) and not os.path.isfile(
                    os.path.join(run, "eval/run/prediction_reference.csv")):
                sys.exit(f"{run}: found only a screen. Run score.py without --screen before comparing.")
        if label in ("", PENDING):
            sys.exit(f"{run}: scoring incomplete. Finish or rerun score.py before comparing.")
        if label and label.startswith("dockq-screen-"):
            sys.exit(f"{run}: a screen cannot be compared as a full report. Run score.py without --screen.")
        found.setdefault(label, []).append(run)
    if len(found) > 1:
        groups = "\n".join(f"  {label or 'original lookup'}: {', '.join(runs)}" for label, runs in found.items())
        sys.exit("These runs used different interface lookups. Run score.py again on the older runs.\n" + groups)


def arguments(argv):
    """(pairs, targets): the command line's pairs, and the set of targets --subset names (None: all)"""
    pairs, path, rest = [], None, iter(argv)
    for a in rest:
        if a == "--subset" or a.startswith("--subset="):
            if path is not None: sys.exit("--subset may be given only once")
            path = a[9:] if "=" in a else next(rest, "")
            if not path: sys.exit("--subset needs a file")
        elif a.startswith("-"): sys.exit(f"{a}: unknown option")
        else: pairs.append(a)
    if not pairs: sys.exit("no runs to compare")
    if path is None: return pairs, None
    with open(path) as f: wanted = set(f.read().split())
    if not wanted: sys.exit(f"{path}: no targets in it")
    return pairs, wanted


def same_targets(runs, wanted):
    """Stop unless the runs were asked for the same targets (run.py's run.json), or all for every target of --subset: a target
    one side was never asked to fold would count as one it failed. A target asked for and not scored still counts as failed."""
    asked = {}
    for run in dict.fromkeys(runs):
        path = os.path.join(run, "run.json")
        # A missing or unreadable run.json is its own failure, and saying "add a targets
        # list" sends the reader to edit a file that is not there. The common cause is a
        # run named without its directory, which is how every other tool here takes it.
        try:
            with open(path, encoding="utf-8") as f: meta = json.load(f)
        except FileNotFoundError:
            hint = ""
            if os.path.isdir(os.path.join("runs", run)):
                hint = f" Did you mean runs/{run}?"
            sys.exit(f"{path}: no such file. Name each run by its path, directory and all, "
                     f"as score.py --run= takes it.{hint}")
        except OSError as e:
            sys.exit(f"{path}: cannot be read ({e.strerror}).")
        except ValueError as e:
            sys.exit(f"{path}: is not valid JSON ({e}). It is written by run.py; a partial "
                     "write from an interrupted run has to be repaired or the run refolded.")
        found = meta.get("targets") if isinstance(meta, dict) else None
        if not isinstance(found, list) or not found or not all(isinstance(t, str) and t.split() == [t] for t in found):
            sys.exit(f"{path}: need a nonempty targets list to distinguish unrequested targets from failures. For a run made before run.py "
                     "wrote it, add \"targets\": [...] with every target it was asked for, folded or not")
        asked[run] = set(found)
    if wanted is not None:
        for run, have in asked.items():
            if wanted - have: sys.exit(f"{run} was not asked for {len(wanted - have)} of the subset's {len(wanted)} targets: {sorted(wanted - have)[:4]}")
    elif len(set(map(frozenset, asked.values()))) > 1:
        sys.exit("These runs were asked for different targets. Name the list to compare with --subset=<file>.\n"
                 + "\n".join(f"  {len(have)} targets: {run}" for run, have in asked.items()))
    return wanted if wanted is not None else next(iter(asked.values()))


def selected(rows, wanted):
    # Filter before looking at ranks, seeds or scores, including in old tables with extra rows.
    return (r for r in rows if wanted is None or r["pdb_id"] in wanted)


def checked_pairs(pairs, wanted=None, same_count=True):
    """Check all models and seeds together before reading any of their scores."""
    parsed = []
    for spec in pairs:
        sides = spec.split(":")
        if len(sides) != 2:
            sys.exit(f"{spec}: expected reference:mode")
        a, b = (side.split(",") for side in sides)
        if any(not r.strip() for r in a + b):
            sys.exit(f"{spec}: empty run path")
        if same_count and len(a) != len(b):
            sys.exit(f"{spec}: as many reference runs as mode runs")
        parsed.append((spec, a, b))
    same_lookup(run for _, a, b in parsed for run in a + b)
    return [(spec, a, b, same_targets(a + b, wanted)) for spec, a, b in parsed]


def top(run, listed=None, wanted=None):
    """(target, chain, chain) -> DockQ in the one sample the model ranks first of the target (ties: the lowest seed, then
    sample); an interface that sample has no score for is reported, never taken from another sample, and so is every
    interface of a target none of whose samples has a finite ranking score. Every interface the run lists is added to `listed`"""
    seen_top, seen = {}, set()
    with open(os.path.join(run, "eval/run/prediction_reference.csv"), newline="") as fp:
        best, unranked = top_samples(selected(csv.DictReader(fp), wanted))
    if unranked: print(f"  {os.path.basename(os.path.normpath(run))}: {len(unranked)} targets without a finite ranking score, counted as unscored: {unranked[:4]}")
    for f in FILES:
        p = os.path.join(run, "eval/run/raw", f)
        if not os.path.exists(p): continue
        with open(p, newline="") as fp:
            for r in selected(csv.DictReader(fp), wanted):
                k = (r["pdb_id"], r["interface_chain_id_1"], r["interface_chain_id_2"])
                seen.add(k)
                if k[0] not in best or sample_id(r) != best[k[0]]: continue
                try:
                    v = float(r["dockq_score"])
                except (TypeError, ValueError):
                    v = None
                if v is not None and not (math.isfinite(v) and 0 <= v <= 1):
                    v = None
                if k in seen_top and seen_top[k] != v:
                    raise ValueError(f"conflicting DockQ for {k} in top sample {best[k[0]]}")
                seen_top[k] = v
    out = {k: v for k, v in seen_top.items() if v is not None}
    if listed is not None: listed |= seen
    if seen - out.keys(): print(f"  {os.path.basename(os.path.normpath(run))}: no DockQ in the top sample for {len(seen - out.keys())} interfaces: {sorted(seen - out.keys())[:4]}")
    return out


def seed_ids(run, wanted):
    with open(os.path.join(run, "eval/run/prediction_reference.csv")) as fp:
        found = {integer_id(r, "seed") for r in selected(csv.DictReader(fp), wanted)}
    with open(os.path.join(run, "run.json"), encoding="utf-8") as fp:
        # Preserve decimal and exponent spellings until integer_id checks the digits.
        declared = json.load(fp, parse_float=str).get("seeds")
    if declared in (None, "", "the input's"):
        return found
    # A seed can lose every selected prediction. It still belongs to the run.
    ids = declared if isinstance(declared, list) else str(declared).split(",")
    requested = {integer_id({"pdb_id": run, "seed": str(s)}, "seed") for s in ids}
    if unexpected := found - requested:
        sys.exit(f"{run}: prediction seeds {sorted(unexpected)} absent from run.json seeds {sorted(requested)}")
    return requested


def paired_by_seed(a, b, wanted=None):
    """two lists of runs, the second in the order that puts each seed beside the same seed: a missing score's place in the
    union of interfaces depends on which runs are paired. Runs of other seeds stay as listed, and are named."""
    def seeds(run):
        return tuple(sorted(seed_ids(run, wanted)))
    sa, sb = [seeds(r) for r in a], [seeds(r) for r in b]
    for runs, side in ((a, sa), (b, sb)):      # (its interfaces would count twice)
        if len(set().union(*side)) != sum(map(len, side)): sys.exit(f"a seed twice among {', '.join(runs)}")
    if sa == sb: return b
    if sorted(sa) == sorted(sb) and len(set(sb)) == len(sb): return [b[sb.index(s)] for s in sa]
    print(f"  {os.path.basename(os.path.normpath(b[0]))}: seeds {sa} against {sb}, paired as listed")
    return b


def main(pairs, wanted=None):
    rng, models = np.random.default_rng(0), []
    parsed = checked_pairs(pairs, wanted)
    # Pairs are resampled independently. A run may stand on both sides of one pair.
    seen = set()
    for _, a, b, _ in parsed:
        runs = {os.path.realpath(r) for r in a + b}
        if overlap := seen & runs:
            sys.exit(f"{min(overlap)}: run appears in more than one pooled pair")
        seen.update(runs)
    for p, a, b, targets in parsed:
        b = paired_by_seed(a, b, targets)
        listed = [set() for _ in a]      # (each seed's interfaces, in either run)
        A, B = ({k + (i,): v for i, r in enumerate(rs) for k, v in top(r, listed[i], targets).items()} for rs in (a, b))
        b = os.path.normpath(b[0])
        keys = sorted(A.keys() | B.keys())
        if not A.keys() & B.keys(): sys.exit(f"{p}: no interface scored in both")
        if len(keys) != len(A.keys() & B.keys()):         # (an unscored one is no acceptable one: dropping it would hide a loss)
            print(f"  {os.path.basename(b)}: {len(keys) - len(A.keys() & B.keys())} interfaces scored in one run only, counted as not acceptable in the other")
        neither = {k + (i,) for i, ks in enumerate(listed) for k in ks} - set(keys)
        if neither: print(f"  {os.path.basename(b)}: {len(neither)} interfaces scored in neither run, left out: {sorted(neither)[:4]}")
        targets = sorted({k[0] for k in keys}); at = {t: i for i, t in enumerate(targets)}
        x = np.zeros((len(targets), 3))                       # interfaces, acceptable by default, acceptable in the mode
        for k in keys: x[at[k[0]]] += (1, A.get(k, 0) >= CUT, B.get(k, 0) >= CUT)
        s = np.stack([x[rng.integers(len(x), size=(1000, len(x)))].sum(1) for _ in range(DRAWS // 1000)]).reshape(-1, 3)
        models.append((os.path.basename(b), x.sum(0), s))
    def line(name, t, s):
        d = 100 * (s[:, 2] - s[:, 1]) / s[:, 0]; lo, hi = np.percentile(d, (2.5, 97.5))
        print(f"{name:32s} {int(t[0]):5d} interfaces  {100*t[1]/t[0]:5.1f}% -> {100*t[2]/t[0]:5.1f}%  {100*(t[2]-t[1])/t[0]:+5.2f} points  [{lo:+.2f}, {hi:+.2f}]")
        return lo
    for m in models: line(*m)
    lo = line("pooled", sum(m[1] for m in models), sum(m[2] for m in models))
    print("PASS" if lo > MARGIN else "FAIL", f"(the interval's low end must be above {MARGIN:g} points)")
    return 0 if lo > MARGIN else 1


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    try:
        sys.exit(main(*arguments(sys.argv[1:])))
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
