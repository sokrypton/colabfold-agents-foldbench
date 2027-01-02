#!/usr/bin/env python3
"""Count samples with an inter-chain polymer CA/P distance strictly below 3 Å.

    python3 interchain.py runs/o-*.tgz --truth data/structures --csv o.csv
    python3 interchain.py --base o.csv --arm runs/n-* --truth data/structures

Offline diagnostic only. Each sample uses its own chain IDs. For all samples
compare the same target, seed and draw. For top samples compare each arm's
own winner for that target and seed. Count each reference target once.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shlex
import sys
import tarfile
from collections import defaultdict
from itertools import product
from pathlib import Path, PurePosixPath

from bonds import CF_HEADER, _is_eval_cif
from foldbench_eval import integer_id, sample_id, top_samples

NEAR = tuple(product((-1, 0, 1), repeat=3))
SAMPLE = re.compile(r"(.+?)(?:_seed(\d+))?_sample(\d+)\.cif")
RANKS = "_ranking_scores.csv"
FIELDS = ["run", "pdb_id", "seed", "sample", "top", "under_3A"]
MISSING = {"", ".", "?"}


def atom_rows(text):
    """The atom_site loop in cf-af3 and FoldBench CIFs. Usually one row per line."""
    lines = (s for s in text.splitlines() if s.strip())
    for line in lines:
        if line.lstrip().startswith("_atom_site."):
            break
    else:
        raise ValueError("no atom_site loop")
    fields = {}
    while line.lstrip().startswith("_atom_site."):
        fields[line.strip().split(".", 1)[1].lower()] = len(fields)
        line = next(lines, "")
    if not {"group_pdb", "label_asym_id", "label_atom_id", "cartn_x", "cartn_y", "cartn_z"} <= fields.keys():
        raise ValueError("missing atom_site labels or coordinates")
    pending = []
    while line:
        raw = line.strip()
        first = raw.split(None, 1)[0].lower()
        if raw.startswith(("#", "_")) or first in ("loop_", "stop_", "global_") or first.startswith(("data_", "save_")):
            break
        values = raw.split()
        if pending or len(values) != len(fields):
            # Only a quote at a field boundary opens a string. O5' is an atom name.
            pending.extend(re.findall(r"""'.*?'(?=\s|$)|".*?"(?=\s|$)|\S+""", raw))
            while len(pending) >= len(fields):
                yield fields, pending[:len(fields)]
                del pending[:len(fields)]
        else:
            yield fields, values
        line = next(lines, "")
    if pending:
        raise ValueError("incomplete atom_site row")


def under_three(data):
    """Use ATOM records in the first model, as written. No chain remapping."""
    sites = []
    first = None
    for c, row in atom_rows(data.decode()):
        if "pdbx_pdb_model_num" in c:
            model = row[c["pdbx_pdb_model_num"]]
            if first is None:
                first = model
            if model != first:
                continue
        if row[c["group_pdb"]].strip("'\"") != "ATOM":
            continue
        atom = row[c["label_atom_id"]].strip("'\"")
        if atom not in ("CA", "P"):
            continue
        chain = row[c["label_asym_id"]].strip("'\"")
        if chain in MISSING:
            raise ValueError("missing polymer chain")
        xyz = tuple(float(row[c[k]]) for k in ("cartn_x", "cartn_y", "cartn_z"))
        if not all(map(math.isfinite, xyz)):
            raise ValueError("non-finite coordinate")
        sites.append((chain, xyz))
    if not sites:
        raise ValueError("no polymer CA or P sites")
    if len({chain for chain, _ in sites}) == 1:
        return False
    cells = defaultdict(list)
    for chain, point in sites:
        x, y, z = (math.floor(t / 3) for t in point)
        for dx, dy, dz in NEAR:
            for other, q in cells.get((x + dx, y + dy, z + dz), ()):
                if other != chain and math.dist(point, q) < 3.0:
                    return True
        cells[x, y, z].append((chain, point))
    return False


def files(path, wanted):
    """Read each member once, keeping just one structure in memory."""
    if os.path.isdir(path):
        for folder, _, names in os.walk(path):
            for name in names:
                fn = Path(folder, name)
                rel = fn.relative_to(path)
                if wanted(rel):
                    yield rel, fn.read_bytes()
    else:
        with tarfile.open(path, "r|*") as tar:
            for member in tar:
                rel = PurePosixPath(member.name)
                if member.isfile() and wanted(rel):
                    with tar.extractfile(member) as f:
                        yield rel, f.read()


def one_seed(meta, fallback):
    """Recover single-seed filenames without guessing a seed from a directory name."""
    seeds = meta.get("seeds")
    settings = meta.get("settings", "")
    if settings is None:
        settings = ""
    if not isinstance(settings, str):
        raise ValueError("invalid run.json settings")
    extra = meta.get("extra", [])
    if extra is None:
        extra = []
    if not isinstance(extra, list) or not all(isinstance(arg, str) for arg in extra):
        raise ValueError("invalid run.json extra flags")
    flags = shlex.split(settings) + extra
    choices = [f.split("=", 1)[1] for f in flags if f.startswith(("--seed=", "--seeds="))]
    if seeds not in (None, "", "the input's"):
        if isinstance(seeds, bool):
            raise ValueError(f"invalid run.json seeds {seeds!r}")
        choices.append(seeds)
    if fallback is not None:
        choices.append(fallback)
    found = set()
    for value in choices:
        items = value if isinstance(value, list) else str(value).split(",")
        for item in items:
            if isinstance(item, bool):
                raise ValueError(f"invalid run.json seeds {value!r}")
            found.add(integer_id({"pdb_id": "run", "seed": item}, "seed"))
    if len(found) > 1 and fallback is not None:
        raise ValueError("--seed disagrees with run metadata")
    return next(iter(found)) if len(found) == 1 else None


def rank_target(target, table, structures):
    """Index by the actual seed and sample IDs, not file order or ranking position."""
    by_seed = defaultdict(list)
    for row in table:
        row["pdb_id"] = target
        if any(not (row.get(k) or "").strip() for k in ("seed", "sample", "ranking_score")):
            raise ValueError(f"{target}: incomplete ranking row")
        sd, draw = sample_id(row)
        by_seed[sd].append(row)
    if not by_seed:
        raise ValueError(f"{target}: empty ranking table")
    for sd, rows in by_seed.items():
        best, _ = top_samples(rows)
        for row in rows:
            _, draw = sample_id(row)
            stem = target + (f"_seed{sd}" if len(by_seed) > 1 else "")
            name = row.get("file") or f"{stem}_sample{draw}.cif"
            if name not in structures:
                raise ValueError(f"{target}: missing ranked file {name}")
            hit, _ = structures.pop(name)
            yield (target, sd, draw), (hit, best.get(target) == (sd, draw))
    structures.pop(target + ".cif", None)   # winner copy


def unranked_target(target, draws, winner):
    """No table. A unique winner copy can still identify the top sample."""
    seeds = defaultdict(dict)
    for (sd, draw), val in draws.items():
        seeds[sd][draw] = val
    for sd, values in seeds.items():
        top = None
        if len(values) == 1:
            top = next(iter(values))
        elif winner is not None and len(seeds) == 1:
            # Identical draws have the same overlap, so the tie does not affect the top count.
            top = min((i for i, v in values.items() if v[1] == winner[1]), default=None)
        for draw, (hit, _) in values.items():
            yield (target, sd, draw), (hit, draw == top)


def load_run(path, seed=None):
    """Read a run in one pass, including archives whose tables follow the structures."""
    def wanted(p):
        return (p.name in ("run.json", "status.csv") or p.name.endswith((RANKS, ".cif"))) and not _is_eval_cif(str(p))

    meta = None
    members = {}
    failed = set()
    for p, data in files(path, wanted):
        if p.name == "status.csv":
            # Like score.py, allow archived targets without a status row.
            # Match run.py's last-row-wins semantics when a resumed status table lists a target twice.
            reader = csv.DictReader(io.StringIO(data.decode()))
            if not reader.fieldnames or not {"pdb_id", "exit"} <= set(reader.fieldnames):
                raise ValueError(f"{path}: malformed status.csv header")
            for row in reader:
                if None in row or row.get("pdb_id") is None or row.get("exit") is None or not row["pdb_id"].strip():
                    raise ValueError(f"{path}: malformed status.csv row")
                target_dir = p.parent / "pred" / row["pdb_id"]
                if row["exit"] != "0":
                    failed.add(target_dir)
                else:
                    failed.discard(target_dir)
            continue
        if p.name == "run.json":
            if meta is not None:
                raise ValueError(f"{path}: expected one run per input")
            meta = json.loads(data)
            if not isinstance(meta, dict):
                raise ValueError(f"{path}: expected JSON object in run.json")
            continue
        if p in members:
            raise ValueError(f"{path}: duplicate member {p}")
        if p.name.endswith(RANKS):
            members[p] = data
        else:
            try:
                hit = under_three(data)
            except ValueError as exc:
                # A failed fold may leave a partial CIF before status.csv arrives.
                members[p] = ValueError(f"{path}: {p}: {exc}")
                continue
            header = CF_HEADER.match(data)
            body = memoryview(data)[header.end():] if header else data
            members[p] = hit, hashlib.sha256(body).digest()

    # As in bonds.py, prefer pred/ over other copies, including in archives.
    pred = any("pred" in p.parts[:-1] for p in members)
    structures, ranks = {}, {}
    for p, data in members.items():
        if p.parent in failed or (pred and "pred" not in p.parts[:-1]):
            continue
        if isinstance(data, ValueError):
            raise data
        if p.name.endswith(RANKS):
            data = list(csv.DictReader(io.StringIO(data.decode())))
            key, dest = p.name[:-len(RANKS)], ranks
        else:
            key, dest = p.name, structures
        if key in dest:
            raise ValueError(f"{path}: ambiguous filename {p.name}")
        dest[key] = data

    meta = meta or {}
    fallback = one_seed(meta, seed)
    out = {}
    for target, table in ranks.items():
        for key, val in rank_target(target, table, structures):
            if key in out or (fallback is not None and key[1] != fallback):
                raise ValueError(f"{path}: duplicate or conflicting seed/sample {key}")
            out[key] = val
    draws = defaultdict(dict)
    for name in list(structures):
        match = SAMPLE.fullmatch(name)
        if match:
            target, sd, draw = match.groups()
            key = (int(sd) if sd is not None else fallback, int(draw))
            if (target in ranks or key in draws[target] or
                    (fallback is not None and key[0] != fallback)):
                raise ValueError(f"{path}: unexpected or duplicate sample {name}")
            draws[target][key] = structures.pop(name)
    for target, samples in draws.items():
        winner = structures.pop(target + ".cif", None)
        out.update(unranked_target(target, samples, winner))
    for name, (hit, _) in structures.items():
        out[name[:-4], fallback, 0] = hit, True
    if not out:
        raise ValueError(f"{path}: no predictions")
    if meta.get("targets"):
        requested, found = set(meta["targets"]), {k[0] for k in out}
        if found - requested:
            raise ValueError(f"{path}: predictions outside run.json targets: {sorted(found - requested)}")
        if requested - found:
            print(f"{path}: {len(requested - found)} targets without predictions", file=sys.stderr)
    return out


def references(path, targets):
    out = {}
    for p, data in files(path, lambda p: p.suffix == ".cif" and p.stem in targets):
        if p.stem in out:
            raise ValueError(f"{path}: duplicate experimental structure {p.stem}")
        out[p.stem] = under_three(data)
    if targets - out.keys():
        raise ValueError(f"missing experimental structures: {sorted(targets - out.keys())}")
    return out


def load_csv(path):
    runs = defaultdict(dict)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{path}: expected interchain.py CSV")
        for r in reader:
            if None in r or any(r[k] is None for k in FIELDS):
                raise ValueError(f"{path}: malformed CSV row")
            key = r["pdb_id"], int(r["seed"]) if r["seed"] else None, int(r["sample"])
            runsample = runs[r["run"]]
            if (not r["run"].strip() or not key[0].strip() or key in runsample or
                    any(r[k] not in ("0", "1") for k in ("under_3A", "top"))):
                raise ValueError(f"{path}: invalid or duplicate sample {key}")
            runsample[key] = r["under_3A"] == "1", r["top"] == "1"
    if not runs:
        raise ValueError(f"{path}: empty report")
    return runs


def load(paths, seed):
    runs, pooled, seen = {}, {}, set()
    for path in paths:
        if path.endswith(".csv"):
            incoming = load_csv(path)
        else:
            incoming = {Path(path).name: load_run(path, seed)}
        for name, rows in incoming.items():
            # No target/seed may span reports. Splitting one run could invent two winners.
            groups = {key[:2] for key in rows}
            if name in runs or seen & groups:
                raise ValueError(f"{path}: duplicate run or target/seed. Separate the two arms with --base and --arm")
            if sum(top for _, top in rows.values()) != len(top_rows(rows)):
                raise ValueError(f"{path}: multiple winners for one target/seed")
            seen.update(groups)
            runs[name] = rows
            pooled.update(rows)
    return runs, pooled


def top_rows(rows):
    return {key[:2]: hit for key, (hit, top) in rows.items() if top}


def all_rows(rows):
    return {key: hit for key, (hit, _) in rows.items()}


def fraction(values):
    return f"{sum(values)}/{len(values)} ({100 * sum(values) / len(values):.2f}%)" if values else "n/a"


def truth_count(keys, truth):
    targets = {k[0] for k in keys}
    return "  experimental " + fraction([truth[t] for t in targets]) if truth else ""


def report(name, rows, truth):
    tops = top_rows(rows)
    unranked = len({k[:2] for k in rows}) - len(tops)
    note = f"  unranked {unranked}" if unranked else ""
    print(f"{name}  all {fraction(all_rows(rows).values())}  top {fraction(tops.values())}"
          + note + truth_count(rows, truth))


def paired(name, a, b, truth):
    keys = a.keys() & b.keys()
    before = [a[k] for k in keys]
    after = [b[k] for k in keys]
    new = sum(not a[k] and b[k] for k in keys)
    gone = sum(a[k] and not b[k] for k in keys)
    delta = f"  change {(new - gone) * 100 / len(keys):+.2f} pp" if keys else ""
    print(f"{name}  base {fraction(before)}  arm {fraction(after)}{delta}  new {new}  gone {gone}"
          f"  base-only {len(a) - len(keys)}  arm-only {len(b) - len(keys)}" + truth_count(keys, truth))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="folders, .tgz archives or interchain.py CSVs for one arm")
    ap.add_argument("--base", nargs="+", help="reference runs for a paired comparison")
    ap.add_argument("--arm", nargs="+", help="candidate runs for a paired comparison")
    ap.add_argument("--truth", help="folder or .tgz of experimental <pdb_id>.cif files")
    ap.add_argument("--seed", type=int, help="known seed for a folder without run.json or a ranking table")
    ap.add_argument("--csv", help="save the sample flags from one arm, without structures")
    ap.add_argument("--by-target", action="store_true", help="also print each target separately")
    args = ap.parse_args(argv)
    if not ((args.runs and not args.base and not args.arm) or
            (args.base and args.arm and not args.runs and not args.csv)):
        ap.error("give runs from one arm, or compare --base ... --arm ... without --csv")
    try:
        runs, a = load(args.runs or args.base, args.seed)
        other, b = load(args.arm or [], args.seed)
        if b:
            if any(key[1] is None for rows in (a, b) for key in rows):
                raise ValueError("paired runs need seed IDs. Supply --seed for a known single seed")
            if a.keys().isdisjoint(b):
                raise ValueError("no matching target, seed and sample")
        targets = {k[0] for k in a} | {k[0] for k in b}
        truth = references(args.truth, targets) if args.truth else {}
        print("Interchain overlaps below 3 Å. Positive change means more overlaps.")
        for label, batches, pool in (("base" if b else "run", runs, a), ("arm", other, b)):
            if not pool:
                continue
            for name, rows in batches.items():
                report(f"{label} {name}", rows, truth)
            report(f"{label} pooled", pool, truth)
        if b:
            paired("paired all", all_rows(a), all_rows(b), truth)
            paired("paired top", top_rows(a), top_rows(b), truth)
        if args.by_target:
            for t in sorted(targets):
                aa, bb = ({k: v for k, v in pool.items() if k[0] == t} for pool in (a, b))
                if b:
                    paired(t + " all", all_rows(aa), all_rows(bb), truth)
                    paired(t + " top", top_rows(aa), top_rows(bb), truth)
                else:
                    report(t, aa, truth)
        if args.csv:
            with open(args.csv, "x", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(FIELDS)
                for name, rows in runs.items():
                    for (t, sd, draw), (hit, top) in rows.items():
                        writer.writerow([name, t, sd, draw, int(top), int(hit)])
    except (OSError, tarfile.TarError, csv.Error, ValueError, TypeError, KeyError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
