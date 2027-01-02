#!/usr/bin/env python3
"""The accuracy rule for a named 8-bit or approximate mode: pooled over models, the paired change in the share of
acceptable interfaces (top-ranked sample, DockQ >= 0.23) must have its whole 95% interval above -2 points.

  python3 pool.py <default run>:<mode run> [<default run>:<mode run> ...]

One pair of scored run folders (score.py's) per model; a model run at several seeds, one folder a seed, is
<default>,<default>:<mode>,<mode>, its seeds' interfaces counted together and resampled with their target. The interval is a paired percentile bootstrap: 20,000 resamples
of the targets within each model, both runs of a pair on the same targets, the models then pooled over interfaces.

--subset=<file> (a list of targets, such as subset-smoke.txt) compares those targets alone, on both sides."""
import csv, glob, json, math, os, sys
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
        try:
            with open(path, encoding="utf-8") as f: meta = json.load(f)
        except FileNotFoundError:
            meta = None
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


def shortfall_cause(run):
    """Why a run is short of interfaces, or None when this run's files cannot say.

    None when eval/run/prediction_reference.csv or eval/targets/ is absent, which is what a
    normal archive looks like. An empty dict means those files were there and named every
    target, so nothing is missing; None means nothing can be concluded. Treating None as "no
    cause found" turns every archived run into a shortfall of unknown cause, which is the
    opposite of what its files support (PLUMB).

    The causes need different remedies, so the guard must not collapse them. The test mirrors the
    selection score.py makes before it writes prediction_reference.csv, rather than guessing from
    the presence of a .cif:

      declared failure   status.csv records a non-zero exit for the target. The run itself says
                         the fold is missing, so pool.py's existing scoring rule counts it; this
                         is not a scoring bug and rescoring cannot help.
      fold failed        the target wrote no .cif at all, with nothing in status.csv saying so.
                         Only folding again helps.
      provenance unknown the run keeps no pred/ directory. The normal archive has no pred/,
                         eval/targets/ or coverage.csv, so an absent structure there says
                         nothing about whether the fold ran (PLUMB): nothing is inferred.
      incomplete output  samples are on disk but score.py would skip the target anyway: the top
                         CIF exists and is zero bytes (score.py treats that as failed even at
                         exit 0), or there is neither a ranking table nor a top CIF. Rescoring
                         the same inputs skips it again, so it is not a scoring bug.
      stale reference    the target would pass that selection, yet prediction_reference.csv does
                         not list it. Rescoring recovers it and costs no GPU.

    The zero-byte and missing-table cases were raised by KITE as a static counterexample to an
    earlier version of this function, which called any target with a .cif on disk a stale
    reference and so would have sent the reader to rescore an output that cannot be rescored."""
    ref = os.path.join(run, "eval", "run", "prediction_reference.csv")
    tdir = os.path.join(run, "eval", "targets")
    if not (os.path.isfile(ref) and os.path.isdir(tdir)):
        return None          # an archive keeps neither: the cause cannot be read at all
    with open(ref, newline="") as f:
        listed = {r["pdb_id"] for r in csv.DictReader(f) if r.get("prediction_path")}
    asked = set()
    for name in sorted(os.listdir(tdir)):
        if not name.endswith(".csv"):
            continue
        with open(os.path.join(tdir, name), newline="") as f:
            asked |= {r["pdb_id"] for r in csv.DictReader(f)}
    failed = set()
    status = os.path.join(run, "status.csv")
    if os.path.isfile(status):
        with open(status, newline="") as f:
            for r in csv.DictReader(f):
                if (r.get("exit") or "").strip() not in ("", "0"):
                    failed.add(r["pdb_id"])
    out = {}
    have_pred = os.path.isdir(os.path.join(run, "pred"))
    for target in sorted(asked - listed):
        d = os.path.join(run, "pred", target)
        top = os.path.join(d, target + ".cif")
        ranks = os.path.join(d, target + "_ranking_scores.csv")
        any_cif = glob.glob(os.path.join(d, "*.cif"))
        if target in failed:
            out[target] = "declared failure"       # status.csv is the run's own word
        elif not have_pred:
            out[target] = "provenance unknown"     # an archive keeps no pred/: infer nothing
        elif not any_cif:
            out[target] = "fold failed"
        elif os.path.exists(top) and os.path.getsize(top) == 0:
            out[target] = "incomplete output"          # score.py counts a zero-byte top as failed
        elif not os.path.exists(ranks) and not os.path.exists(top):
            out[target] = "incomplete output"          # samples alone: score.py skips the target
        else:
            out[target] = "stale reference"
    return out


def coverage_of(run):
    """{task: (asked, scored, unscorable, unscorable_ids, scored_ids)} from score.py's coverage.csv,
    or None if absent. scored_ids is None for a run scored before that column existed.

    asked counts every interface the task table requests, including those score.py declared
    unscorable: an interface the crystal itself cannot support is absent from every run of the
    panel, so it is not a shortfall. Callers comparing scored against asked must subtract the
    declared unscorable ids first, or every healthy run reads as short."""
    path = os.path.join(run, "coverage.csv")
    if not os.path.isfile(path):
        return None
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ids = tuple(sorted(row.get("unscorable_ids", "").split()))
            # the numeric column is the authority: a truncated or absent id list must not
            # turn a declared unscorable into a shortfall (KITE)
            unscorable = int(row.get("unscorable") or len(ids))
            if ids and len(ids) != unscorable:
                sys.exit("%s: coverage.csv says unscorable %d for %s but names %d ids"
                         % (run, unscorable, row["task"], len(ids)))
            raw = row.get("scored_ids")
            named = tuple(sorted(raw.split())) if raw is not None else None
            if named is not None and len(named) != int(row["scored"]):
                sys.exit("%s: coverage.csv says scored %s for %s but names %d ids"
                         % (run, row["scored"], row["task"], len(named)))
            out[row["task"]] = (int(row["asked"]), int(row["scored"]), unscorable, ids, named)
    return out


def _of_wanted(named, wanted):
    """The ids of `named` whose target is in `wanted` (every id when wanted is None)."""
    if wanted is None:
        return set(named)
    return {i for i in named if i.split(":", 1)[0] in wanted}


def _shortfall_lines(run, cov, wanted):
    """One line per task this run did not finish, and what to do about each."""
    short = ", ".join(
        "%s %d/%d" % (t, scored, asked - unscorable)
        for t, (asked, scored, unscorable, _, _) in sorted(cov.items())
        if scored + unscorable != asked)
    if not short:
        return []
    lines = ["  " + run + ": " + short]
    cause = shortfall_cause(run) or {}
    for why, what in (("stale reference", "rescore, the fold is on disk"),
                      ("declared failure", "the run records a non-zero exit, counted as a miss"),
                      ("fold failed", "never folded, rescoring cannot help"),
                      ("incomplete output", "incomplete output, rescoring skips it again"),
                      ("provenance unknown", "no pred/ in this run, so nothing is inferred")):
        names = sorted(t for t, w in cause.items() if w == why)
        if names:
            lines.append("      " + what + ": " + ", ".join(names))
    if not cause:
        lines.append("      cause not determined from this run's files")
    return lines


def _diagnosable(run):
    """Whether a shortfall of this run needs acting on, or belongs to the scoring rule instead.

    False only when the run declared the whole shortfall itself, through a non-zero exit in
    status.csv: the fold is known to be missing, pool.py's existing rule counts the miss, and
    there is no stale input to repair (PLUMB).

    A run whose cause cannot be read at all -- an archive keeps no eval/targets/ or pred/ --
    is still short by its OWN coverage.csv, which is a recorded fact and not an inference from
    an absent structure, so it is reported with the cause left open."""
    cause = shortfall_cause(run)
    if not cause:
        return True
    return not all(w in ("declared failure", "provenance unknown") for w in cause.values())


def same_coverage(a, b, wanted, allow=False):
    """Stop unless the two arms of ONE pair scored the same interfaces of the targets compared.

    An interface that even the crystal cannot score is a property of the target, so it is the
    same in every run and coverage.csv names it. Any OTHER shortfall belongs to the run: a
    prediction missing from prediction_reference.csv can make FoldBench's evaluator raise on an
    absent path, the interface is dropped, and score.py still reports unscorable 0 and exits 0.
    compare.py then leaves it out of the mean and pool.py out of the share, so a run scored on
    fewer interfaces than its pair is compared without a word.

    Each arm is checked against its OWN request before the two are compared with each other: two
    arms short of the SAME interface present equal sets, and comparing sets alone returned early
    and passed them (ORBIT). A shortfall the run declares itself, through a non-zero exit in
    status.csv, stays with the existing scoring rule instead; a run with no pred/ directory, as
    in a normal archive, supports no inference at all (PLUMB).

    Checked per pair and against the targets that pair compares: a run scored over a wider panel
    than --subset asks for is not short, it is wider, and grouping every model of every pair
    together reported that as a difference (PLUMB). Where coverage.csv names the scored
    interfaces the check is exact; where it does not, counts alone cannot distinguish two runs
    short by the same number on different interfaces, and the message says so."""
    runs = list(dict.fromkeys(list(a) + list(b)))
    cov = {r: c for r, c in ((r, coverage_of(r)) for r in runs) if c is not None}
    if len(cov) < 2:
        return                              # runs scored before coverage.csv
    named = {r: c for r, c in cov.items() if all(v[4] is not None for v in c.values())}

    # Each arm against its OWN request first, before the two are compared with each other.
    # Two runs short of the same interface present equal sets and returned early here, while
    # each of them was stale: T1 and T2 asked, T2 missing from both prediction lists, both
    # exit 0, PASS reported on one interface (ORBIT). A shortfall the run itself declares --
    # status.csv records a non-zero exit -- is exempt: the fold is known to be missing, so it
    # belongs to the existing scoring rule rather than to this diagnostic, and a run that keeps
    # no pred/ lets nothing be inferred at all (PLUMB).
    exact = len(named) == len(cov)

    # Between the arms first, where coverage.csv names the interfaces: this is the exact check
    # and it is the one that can name what differs.
    if exact:
        keys = {}
        for run, c in named.items():
            sel = frozenset((t, i) for t, v in c.items() for i in _of_wanted(v[4], wanted))
            keys.setdefault(sel, []).append(run)
        if len(keys) > 1:
            groups = []
            for sel, members in sorted(keys.items(), key=lambda kv: -len(kv[1])):
                groups.append("  " + ", ".join(members) + ": %d interfaces scored" % len(sel))
            every = set.union(*(set(s) for s in keys))
            for sel, members in keys.items():
                absent = sorted("%s %s" % (t, i) for t, i in every - set(sel))
                if absent:
                    groups.append("    missing from " + ", ".join(members) + ": "
                                  + ", ".join(absent[:8])
                                  + (" (+%d more)" % (len(absent) - 8) if len(absent) > 8 else ""))
            for run in named:
                groups += _shortfall_lines(run, cov[run], wanted)
            _stop(["These runs did not score the same interfaces, so the comparison would "
                   "silently rest", "on the interfaces they share."], groups, allow)

    # Then each arm against its OWN request. Reached when the two arms named the SAME
    # interfaces -- equal sets returned here and passed a pair where each arm was stale on the
    # same target, which reported PASS on the one interface both had (ORBIT) -- and when
    # coverage.csv does not name them at all, where counts are all this run's files support.
    # A shortfall the run declares itself, through a non-zero exit in status.csv, is exempt:
    # the fold is known to be missing and belongs to the existing scoring rule rather than to
    # this diagnostic. A run with no pred/ directory, as in a normal archive, supports no
    # inference at all (PLUMB).
    own = []
    for run, c in cov.items():
        if not any(s + u != k for k, s, u, _, _ in c.values()):
            continue
        if not _diagnosable(run):
            continue
        own += _shortfall_lines(run, c, wanted)
    if own:
        head = ["A run did not score every interface it was asked for, so its own arm rests on "
                "fewer", "interfaces than the pair compares, whether or not the other arm is "
                "short of the same ones."]
        if not exact:
            head += ["These runs were scored before coverage.csv named the scored interfaces,",
                     "so this check can only establish that each run is short of its OWN",
                     "request: it cannot tell two arms short by the same count on DIFFERENT",
                     "interfaces apart. Rescore with a current score.py for the exact check."]
        _stop(head, own, allow)


def _stop(head, groups, allow):
    """Print or exit with a coverage message, naming what each denominator would then be."""
    message = "\n".join(head + [
        "Each short run is listed with the cause of its shortfall: a stale",
        "eval/run/prediction_reference.csv is repaired by score.py alone and needs no GPU, while a",
        "fold that never ran needs the fold. An interface unscorable even for the crystal is shared",
        "by every run and does not appear here.",
        "A one-sided score is not dropped the same way by each number, so comparing anyway is not",
        "one comparison on a smaller panel (KITE): compare.py's mean uses the INTERSECTION of the",
        "two arms, its share of acceptable uses the REFERENCE arm's keys, and pool.py's share uses",
        "the UNION. An interface only one arm scored therefore leaves the mean, counts against the",
        "share when the reference has it, and counts in pool's denominator either way.",
        "Set FOLDBENCH_ALLOW_COVERAGE_DIFFERENCE=1 to compare anyway.",
    ] + groups)
    if allow:
        print(message, file=sys.stderr)
        return
    sys.exit(message)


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
    out = []
    for spec, a, b in parsed:
        targets = same_targets(a + b, wanted)
        same_coverage(a, b, targets,
                      allow=os.environ.get("FOLDBENCH_ALLOW_COVERAGE_DIFFERENCE") == "1")
        out.append((spec, a, b, targets))
    return out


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
