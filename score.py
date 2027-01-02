"""Score a run (run.py) with FoldBench's own evaluation: its evaluate.py, with one later correction of FoldBench's
(foldbench_eval.py: each interface gets its own DockQ) (OpenStructure 2.8 and DockQ v2 on every sample against the ground truth) and task_score_summary.py (the highest-ranked available result, with success rate for an
interface - DockQ >= 0.23, or ligand RMSD < 2 A with lDDT-PLI > 0.8 - and mean lDDT for a monomer).

    scorer/py/bin/python score.py --run=<dir>

with what get_inputs.py unpacked. With an installation of your own: a Python with requirements.txt, and --foldbench=<FoldBench
clone> --truth=<ground truth dir> --ost=<the FoldBench conda env's bin>.

For an interface-only diagnostic in <run>/screen/, add --screen. See README.md for the omitted metrics.

Each sample is first given FoldBench's postprocessing (algorithms/Protenix/postprocess.py: occupancy 1, B-factor 0, an
entity table of polymer and non-polymer), as every model on its leaderboard was. Writes <run>/eval/ (FoldBench's
layout, the run as one algorithm), <run>/summary.csv, and <run>/coverage.csv: per task, how many of the subset's
interfaces or chains have a score in the target's top sample, and how many of the rest FoldBench cannot score
even with the crystal as the prediction (its evaluate.py run on the crystal in <run>/eval-self/). FoldBench's
summary can rank after dropping missing metrics. Coverage always ranks first, breaking ties by seed then sample. The
crystal stands in as an AF3-family model would write it: its selenomethionines (MSE) as methionine (MET), the residue
every such model writes there (AlphaFold 3's and Protenix's featurisers both convert it) - OpenStructure's ligand scorer
fails on the mismatch (8ork), so no AF3-family prediction can be scored on such an interface.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile

import biotite.structure.io.pdbx as pdbx

from foldbench_eval import DOCKQ_TASKS, LOOKUP, PENDING, SCREEN, integer_id, interface_key as key, sample_id, top_rows, top_samples

TASKS = ["interface_protein_protein", "interface_antibody_antigen", "interface_protein_ligand", "interface_protein_peptide",
         "interface_protein_dna", "interface_protein_rna", "monomer_protein", "monomer_dna", "monomer_rna"]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def postprocess(src, dst):
    """FoldBench's PostProcess.process_file, as it is."""
    cif = pdbx.CIFFile.read(src)
    block = cif.block
    site = block.get("atom_site")
    n = len(site["group_PDB"])
    site["occupancy"] = pdbx.CIFColumn(pdbx.CIFData(["1"] * n))
    site["B_iso_or_equiv"] = pdbx.CIFColumn(pdbx.CIFData(["0"] * n))
    kind = {}
    for entity, group in zip(site["label_entity_id"].as_array().tolist(), site["group_PDB"].as_array().tolist()):
        if entity not in kind:
            kind[entity] = ("polymer" if group == "ATOM" else "non-polymer", group)
        elif kind[entity][1] != group:
            kind[entity] = ("polymer", group)
    block["entity"] = pdbx.CIFCategory({"id": list(kind), "type": [kind[k][0] for k in kind]})
    part = dst + ".part"
    cif.write(part)
    os.replace(part, dst)


def detail_matches_sample(filename, pdb_id, target_key, raw_prefixes):
    """True when a cached FoldBench detail JSON belongs to (pdb_id, seed, sample),
    including pandas float-upcast spellings like '{pdb_id}_44.0_0.0_*.json'."""
    if not filename.endswith(".json"):
        return False
    if any(filename.startswith(p) for p in raw_prefixes):
        return True
    head = f"{pdb_id}_"
    if not filename.startswith(head):
        return False
    parts = filename[len(head):].split("_")
    if len(parts) < 3:
        return False
    try:
        return sample_id({"pdb_id": pdb_id, "seed": parts[0], "sample": parts[1]}) == target_key
    except ValueError:
        return False


# Written into post-sha256.json by a kit that removes every spelling of a refolded sample's details (pandas can write 42.0_0.0
# for 42_0). A cache without it came from an older kit, which removed only the integer spelling: a float-spelled detail can
# then be older than the prediction its digest vouches for, so such details are dropped once before the cache is trusted.
ALIASES_CHECKED = "(kit) detail aliases checked"


def remove_details(detail_dir, pdb_id, raw_seed, raw_sample, seed, sample, keep_integer=False):
    """Remove the sample's cached FoldBench detail JSONs; with keep_integer, only the spellings other than {pdb_id}_{seed}_{sample}_."""
    if not os.path.isdir(detail_dir):
        return
    integer = f"{pdb_id}_{seed}_{sample}_"
    prefixes = {f"{pdb_id}_{raw_seed}_{raw_sample}_", integer}
    for fn in os.listdir(detail_dir):
        if keep_integer and fn.startswith(integer):
            continue
        if detail_matches_sample(fn, pdb_id, (seed, sample), prefixes):
            path = os.path.join(detail_dir, fn)
            if os.path.isfile(path):
                os.remove(path)


def stage_prediction(src, dst, previous, current):
    name = os.path.basename(dst)
    source = digest(src)
    saved = digest(dst) if os.path.isfile(dst) and os.path.getsize(dst) else None
    if saved and previous.get(name) == [source, saved]:
        current[name] = [source, saved]
        return None
    staged = dst[:-4] + ".new.cif"
    postprocess(src, staged)
    refreshed = digest(staged)
    current[name] = [source, refreshed]
    # Keep a legacy run's details when the regenerated file matches byte for byte.
    if name not in previous and refreshed == saved:
        os.remove(staged)
        return None
    return staged


def _stage_one(job):
    """stage_prediction for one sample, in a worker: its staged file, and its entry for the digest cache."""
    src, dst, previous = job
    current = {}
    return stage_prediction(src, dst, previous, current), current


def single_sample_seed(meta, pdb_id):
    # run.py stores flags after -- separately from its own --seeds.
    flags = meta.get("extra", [])
    if not isinstance(flags, list) or not all(isinstance(arg, str) for arg in flags):
        sys.exit(f"{pdb_id}: invalid run.json extra flags for seed selection")
    settings = meta.get("settings", "")
    if not isinstance(settings, str):
        sys.exit(f"{pdb_id}: invalid run.json settings for seed selection")
    try:
        flags = shlex.split(settings) + flags
    except ValueError as exc:
        sys.exit(f"{pdb_id}: invalid run.json settings for seed selection ({exc})")
    ids = {seed_id(arg.partition("=")[2], pdb_id) for arg in flags if arg.startswith(("--seed=", "--seeds="))}
    if meta.get("seeds") not in (None, "", "the input's"):
        ids.add(seed_id(meta["seeds"], pdb_id))
    if len(ids) > 1:
        sys.exit(f"{pdb_id}: conflicting run.json seeds {sorted(ids)} without a ranking table")
    return next(iter(ids), "0")


def seed_id(seeds, pdb_id):
    if isinstance(seeds, list):
        items = seeds
    elif isinstance(seeds, str):
        items = seeds.split(",")
    elif isinstance(seeds, bool):
        sys.exit(f"{pdb_id}: invalid run.json seeds {seeds!r} without a ranking table")
    else:
        items = [seeds]
    if len(items) != 1:
        sys.exit(f"{pdb_id}: expected a single seed without a ranking table, got run.json seeds {seeds!r}")
    item = items[0]
    if isinstance(item, bool):
        sys.exit(f"{pdb_id}: invalid run.json seeds {seeds!r} without a ranking table")
    try:
        return str(integer_id({"pdb_id": pdb_id, "seed": item}, "seed"))
    except ValueError as exc:
        sys.exit(f"{exc} (from run.json seeds {seeds!r} without a ranking table)")


ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--screen", action="store_true", help="interface screening only, in <run>/screen. Full scoring is the default")
HERE = os.path.dirname(os.path.abspath(__file__))
ap.add_argument("--foldbench", default=os.path.join(HERE, "scorer", "foldbench"))
ap.add_argument("--truth", default=os.path.join(HERE, "data", "structures"))
ap.add_argument("--ost", default=os.path.join(HERE, "scorer", "ost", "bin"), help="the bin/ of FoldBench's conda environment (ost, its python)")
args = ap.parse_args()
run, fb, ost = os.path.abspath(args.run), os.path.abspath(args.foldbench), os.path.abspath(args.ost)
for path in (run, fb, ost, os.path.abspath(args.truth)):
    if len(path.split()) != 1:
        sys.exit(f"{path}: FoldBench's scripts pass paths to a shell unquoted, so a path cannot hold a space")
# Keep both the evaluation root and FoldBench algorithm name distinct. No
# screen writes a full-report marker, summary, or eval/run table.
NAME = "screen" if args.screen else "run"
report = os.path.join(run, "screen") if args.screen else run
ev = os.path.join(report, "eval")
evaluator = [os.path.join(ost, "python"), os.path.join(HERE, "foldbench_eval.py")]
if args.screen:
    evaluator.append("--screen")
post = os.path.join(ev, "post")
os.makedirs(post, exist_ok=True)
os.makedirs(os.path.join(ev, NAME), exist_ok=True)

# A failed fold may already have written its ranking table. Archives can lack status rows or keep only samples.
status_path = os.path.join(run, "status.csv")
failed = set()
if os.path.exists(status_path):
    for r in csv.DictReader(open(status_path)):
        t = r["pdb_id"]
        out = os.path.join(run, "pred", t, f"{t}.cif")
        empty = os.path.exists(out) and (not os.path.isfile(out) or os.path.getsize(out) == 0)
        if r["exit"] != "0" or empty:
            failed.add(t)
# A resumed run can name a different file on every invocation. Use the
# recorded union for both the prediction table and the requested tasks.
with open(os.path.join(run, "run.json"), encoding="utf-8") as f:
    meta = json.load(f, parse_float=str)
if "targets" in meta:
    subset = set(meta["targets"])
else:  # older runs stored only a filename
    with open(meta["subset"]) as f:
        subset = set(f.read().split())
targets = sorted((set(os.listdir(os.path.join(run, "pred"))) & subset) - failed)

# Missing markers identify old runs. A failed rescore must remain distinguishable
# from an old run even if it stops between rewriting the ranking and the scores.
lookup = os.path.join(ev, "lookup.txt")
with open(lookup, "w") as f:
    f.write(PENDING + "\n")

# Restored predictions can predate their cached copies. Check both files so an
# interrupted rescore cannot pair a replaced structure with the old digest.
cache = os.path.join(ev, "post-sha256.json")
try:
    with open(cache) as f:
        previous = json.load(f)
except FileNotFoundError:
    previous = {}
current = {ALIASES_CHECKED: True}
aliases_checked = previous.get(ALIASES_CHECKED) is True
refs = []
stage = []      # (staged below, all at once)
for pdb_id in targets:
    d = os.path.join(run, "pred", pdb_id)
    ranks = os.path.join(d, f"{pdb_id}_ranking_scores.csv")
    top = os.path.join(d, f"{pdb_id}.cif")
    if os.path.exists(ranks):
        with open(ranks, newline="") as f:
            rows = list(csv.DictReader(f))
        # A truncated row can end before or after the comma. A blank score can promote another sample.
        if not rows or any(not (r.get(k) or "").strip() for r in rows for k in ("seed", "sample", "ranking_score")):
            sys.exit(f"{ranks}: expected one or more rows with nonblank seed, sample and ranking_score")
    elif os.path.exists(top):
        # (one seed and one sample - Boltz-2's own default: cf-af3 writes the fold alone, with no ranking table)
        seed = single_sample_seed(meta, pdb_id)
        summ = os.path.join(d, f"{pdb_id}_summary_confidences.json")
        score = json.load(open(summ)).get("ranking_score", 1.0) if os.path.exists(summ) else 1.0
        rows = [{"seed": seed, "sample": "0", "ranking_score": score, "file": top}]
    else:
        continue                                   # (not folded: counted as unscored)
    # Match the integer keys used by top_samples() and Joint.top() even
    # when a CSV round trip rendered 75 as 75.0. Check for aliases before
    # staging so two rows cannot overwrite the same prediction.
    try:
        ids = [sample_id(dict(r, pdb_id=pdb_id)) for r in rows]
    except ValueError as exc:
        sys.exit(f"{ranks}: {exc}")
    if len(set(ids)) != len(ids):
        sys.exit(f"{ranks}: duplicate seed and sample")
    several = len({seed for seed, _ in ids}) > 1
    for r, (seed, sample) in zip(rows, ids):
        stem = f"{pdb_id}_seed{seed}" if several else pdb_id
        name = r.get("file") or f"{stem}_sample{sample}.cif"
        src = os.path.join(d, name)
        if not r.get("file") and not os.path.isfile(src):
            # Older exports may also use the literal CSV spelling on disk.
            raw_stem = f"{pdb_id}_seed{r['seed']}" if several else pdb_id
            src = os.path.join(d, f"{raw_stem}_sample{r['sample']}.cif")
        dst = os.path.join(post, f"{pdb_id}_seed{seed}_sample{sample}.cif")
        stage.append((pdb_id, r["seed"], r["sample"], seed, sample, src, dst))
        refs.append({"pdb_id": pdb_id, "seed": seed, "sample": sample, "ranking_score": r["ranking_score"],
                     "prediction_path": dst})
# Postprocess the samples in parallel, each as stage_prediction does alone; then publish them one by one, in order.
# (a target folded again since: its new structure; drop any cached FoldBench detail JSONs for this sample)
jobs = [(src, dst, {k: previous[k] for k in (os.path.basename(dst),) if k in previous}) for *_, src, dst in stage]
workers = int(os.environ.get("FOLDBENCH_WORKERS", "0")) or \
    (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
if workers > 1 and len(jobs) > 1:
    import multiprocessing
    # (fork: this script runs at import, so a spawned worker would run it again)
    with multiprocessing.get_context("fork").Pool(min(workers, len(jobs))) as pool:
        staged_all = pool.map(_stage_one, jobs, chunksize=1)
else:
    staged_all = [_stage_one(j) for j in jobs]
detail_dir = os.path.join(ev, NAME, "detail")
for (pdb_id, raw_seed, raw_sample, seed, sample, src, dst), (staged, entry) in zip(stage, staged_all):
    current.update(entry)
    if staged:
        remove_details(detail_dir, pdb_id, raw_seed, raw_sample, seed, sample)
        os.replace(staged, dst)  # Publish only after removing the old details.
    elif not aliases_checked:
        remove_details(detail_dir, pdb_id, raw_seed, raw_sample, seed, sample, keep_integer=True)
with open(cache + ".part", "w") as f:
    json.dump(current, f)
os.replace(cache + ".part", cache)
with open(os.path.join(ev, NAME, "prediction_reference.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["pdb_id", "seed", "sample", "ranking_score", "prediction_path"])
    w.writeheader()
    w.writerows(refs)

# Keep a requested target even if it has no prediction.
tdir = os.path.join(ev, "targets")
os.makedirs(tdir, exist_ok=True)
for old in os.listdir(tdir):
    if old.endswith(".csv"):
        os.remove(os.path.join(tdir, old))
present = []
omitted = {}
for task in TASKS:
    rows = list(csv.DictReader(open(os.path.join(fb, "targets", f"{task}.csv"))))
    keep = [r for r in rows if r["pdb_id"] in subset]
    if not keep:
        continue
    if args.screen and task.startswith("monomer_"):
        omitted[task] = len(keep)
        continue
    present.append(task)
    with open(os.path.join(tdir, f"{task}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(keep)

if not present:
    if args.screen:
        sys.exit("no interface tasks requested. Use full scoring for monomers")
    sys.exit("no task has a scored target")
for task in TASKS:
    for suffix in ("ost", "dockqv2"):
        stale = os.path.join(ev, NAME, "raw", f"{task}_{suffix}.csv")
        if os.path.isfile(stale):
            os.remove(stale)
env = {**os.environ, "PATH": ost + os.pathsep + os.environ.get("PATH", "")}
# One BLAS thread a comparison. OpenStructure's OpenBLAS otherwise starts a thread for every CPU and spins them: about 7 s of
# CPU at each start, against 0.45 s, for every one of the run's comparisons (765 for 150 targets). The scores are the same
# (OpenBind-0 seed 50: every value of every table and comparison) and the whole score takes a third of the time.
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    env.setdefault(k, "1")
# OpenStructure's TM-score (bindings.WrappedMMAlign, about half of a comparison) from fastmm/build.sh's library when it is built:
# OpenStructure 2.8.0's own US-align code, the same arithmetic, with each refinement step computed once per call. Every value
# of every table and comparison is the same (OpenBind-0 seed 50: all 607 calls checked against the built-in one, FASTMM_CHECK=1).
# Only where the --ost install is the one it was built from, OpenStructure 2.8.0 with a 32-bit Real (fastmm_patch.supported);
# any other install scores with its own TM-score, and says so here.
_fastmm = os.environ.get("FOLDBENCH_FASTMM_LIB") or os.path.join(HERE, "scorer", "fastmm", "libfastmm.so")
if os.environ.get("FOLDBENCH_FASTMM", "1") != "0" and os.path.isfile(_fastmm):
    _probe = subprocess.run([os.path.join(ost, "python"), "-c", "import sys; sys.path.insert(0, sys.argv[1]); import fastmm_patch; "
                             "ok, why = fastmm_patch.supported(); print('ok' if ok else why)", os.path.join(HERE, "fastmm")],
                            env=env, capture_output=True, text=True)
    _why = (_probe.stdout.strip().splitlines() or [f"the OpenStructure check failed (exit {_probe.returncode})"])[-1]
    if _why == "ok":
        env["FASTMM_LIB"] = _fastmm
        env["PYTHONPATH"] = os.pathsep.join(p for p in (os.path.join(HERE, "fastmm"), env.get("PYTHONPATH")) if p)
    else:
        print(f"fastmm: {_why} - scoring with OpenStructure's own TM-score (same scores, without the speedup)", file=sys.stderr)
py = os.path.join(ost, "python")
r = subprocess.run([*evaluator, "--targets_dir", tdir, "--evaluation_dir", ev, "--algorithm_name", NAME,
                    "--ground_truth_dir", os.path.abspath(args.truth), "--targets", *present],
                   cwd=fb, env=env, capture_output=True, text=True)
open(os.path.join(ev, "evaluate.log"), "w").write(r.stdout + r.stderr)
if r.returncode:
    sys.exit(f"evaluate.py failed (exit {r.returncode}): see {ev}/evaluate.log")

# coverage: each task's interfaces (or chains) with a score at their top-ranked sample, of those the subset asks for
def as_predicted(src, dst):
    """The crystal src as an AF3-family model writes it, to dst: MSE as MET (Se as the S of SD), so the self-check asks
    whether a perfect prediction in the model's own residues could be scored. False when src has no MSE (use src)."""
    cif = pdbx.CIFFile.read(src)
    a = cif.block["atom_site"]
    comp = a["label_comp_id"].as_array()
    mse = comp == "MSE"
    if not mse.any():
        return False
    def put(col, fn):
        if col in a:
            v = a[col].as_array().astype(object)
            v[mse] = [fn(x) for x in v[mse]]
            a[col] = pdbx.CIFColumn(pdbx.CIFData(v.astype(str)))
    put("label_comp_id", lambda x: "MET")
    put("auth_comp_id", lambda x: "MET")
    put("group_PDB", lambda x: "ATOM")
    put("label_atom_id", lambda x: "SD" if x == "SE" else x)
    put("auth_atom_id", lambda x: "SD" if x == "SE" else x)
    put("type_symbol", lambda x: "S" if x.upper() == "SE" else x)
    if "entity_poly_seq" in cif.block:
        e = cif.block["entity_poly_seq"]
        v = e["mon_id"].as_array().astype(object)
        v[v == "MSE"] = "MET"
        e["mon_id"] = pdbx.CIFColumn(pdbx.CIFData(v.astype(str)))
    cif.write(dst)
    return True


def raw_table(evdir, task):
    tool = "dockqv2" if task in DOCKQ_TASKS else "ost"
    return os.path.join(evdir, NAME, "raw", f"{task}_{tool}.csv")


def raw_rows(path):
    if not os.path.isfile(path):
        return
    with open(path, newline="") as f:
        rows = csv.DictReader(f)
        if "pdb_id" in (rows.fieldnames or []):
            yield from rows


def finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def metric_ok(value, lo, hi=None):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v >= lo and (hi is None or v <= hi)


def chosen(evdir):
    with open(os.path.join(evdir, NAME, "prediction_reference.csv"), newline="") as f:
        best, _ = top_samples(csv.DictReader(f))
    return best


def scored_in(evdir, task, best=None):
    """The scored keys for the selected samples, or any sample for the upstream summary."""
    rows = raw_rows(raw_table(evdir, task))
    if best is not None:
        rows = top_rows(rows, best)
    if task == "interface_protein_ligand":
        # FoldBench writes lddt-pli. Both measurements must come from the same sample.
        return {key(x) for x in rows if metric_ok(x.get("rmsd"), 0.0) and metric_ok(x.get("lddt-pli", x.get("lddt_pli")), 0.0, 1.0)}
    metric = "dockq_score" if task.startswith("interface") else "lddt"
    return {key(x) for x in rows if metric_ok(x.get(metric), 0.0, 1.0)}


want = {t: {key(x) for x in csv.DictReader(open(os.path.join(tdir, f"{t}.csv")))} for t in present}
best = chosen(ev)
scored = {t: want[t] & scored_in(ev, t, best) for t in present}

if not args.screen:
    # FoldBench cannot summarize an empty table. For DNA and RNA it also reads lDDT from OST before DockQ v2.
    summed = []
    for t in present:
        # FoldBench drops missing metrics before ranking. Keep its task list independent of coverage.
        if not scored[t] and not (want[t] & scored_in(ev, t)):
            continue
        if t in DOCKQ_TASKS:
            ost_raw = os.path.join(ev, NAME, "raw", f"{t}_ost.csv")
            if not any(finite(x.get("lddt")) and key(x) in want[t] for x in raw_rows(ost_raw)):
                continue
        summed.append(t)
    if not summed:
        sys.exit("no task has a scored target")
    # A successful exit alone cannot distinguish a new summary from one left by a previous run.
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        summary = os.path.join(tmp, "summary.csv")
        r = subprocess.run([py, "task_score_summary.py", "--evaluation_dir", ev, "--target_dir", tdir,
                            "--output_path", summary, "--algorithm_names", NAME,
                            "--targets", *summed, "--metric_type", "rank"], cwd=fb, env=env, capture_output=True, text=True)
        with open(os.path.join(ev, "summary.log"), "w") as log:
            log.write(r.stdout + r.stderr)
        if r.returncode:
            sys.exit(f"task_score_summary.py failed (exit {r.returncode}): see {ev}/summary.log")
        if not os.path.isfile(summary):
            sys.exit(f"task_score_summary.py did not write summary.csv: see {ev}/summary.log")
        with open(summary) as f:
            summary_text = f.read()
        if not summary_text.strip():
            sys.exit(f"task_score_summary.py wrote an empty summary.csv: see {ev}/summary.log")
        os.replace(summary, os.path.join(run, "summary.csv"))

# an unscored one FoldBench cannot score even with the crystal as the prediction (7uyn's modified DNA: DockQ v2 fails on
# the crystal against itself; 8ork's selenomethionines, which every AF3-family model writes as MET) is no model's
# failure: the crystal, as such a model would write it (as_predicted), through the same evaluate.py, says which
missing = {t: want[t] - scored[t] for t in present if want[t] - scored[t]}
unscorable = {t: set() for t in present}
if missing:
    selfev = os.path.join(report, "eval-self")
    os.makedirs(os.path.join(selfev, NAME), exist_ok=True)
    os.makedirs(os.path.join(selfev, "targets"), exist_ok=True)
    pdbs = sorted({k[0] for ks in missing.values() for k in ks})
    os.makedirs(os.path.join(selfev, "crystal"), exist_ok=True)
    def stand_in(p):
        src = os.path.join(os.path.abspath(args.truth), f"{p}.cif")
        dst = os.path.join(selfev, "crystal", f"{p}.cif")
        return dst if as_predicted(src, dst) else src
    with open(os.path.join(selfev, NAME, "prediction_reference.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pdb_id", "seed", "sample", "ranking_score", "prediction_path"])
        w.writeheader()
        w.writerows({"pdb_id": p, "seed": 0, "sample": 0, "ranking_score": 1, "prediction_path": stand_in(p)} for p in pdbs)
    self_best = chosen(selfev)
    for t in missing:
        rows = [x for x in csv.DictReader(open(os.path.join(tdir, f"{t}.csv"))) if key(x) in missing[t]]
        with open(os.path.join(selfev, "targets", f"{t}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    # A table left by an earlier self-check cannot confirm that this one ran.
    expected = [raw_table(selfev, t) for t in missing]
    for path in expected:
        if os.path.isfile(path):
            os.remove(path)
    r = subprocess.run([*evaluator, "--targets_dir", os.path.join(selfev, "targets"), "--evaluation_dir", selfev,
                        "--algorithm_name", NAME, "--ground_truth_dir", os.path.abspath(args.truth),
                        "--targets", *missing], cwd=fb, env=env, capture_output=True, text=True)
    open(os.path.join(selfev, "evaluate.log"), "w").write(r.stdout + r.stderr)
    if r.returncode:
        sys.exit(f"self evaluate.py failed (exit {r.returncode}): see {selfev}/evaluate.log")
    for path in expected:
        if not os.path.isfile(path):
            sys.exit(f"self evaluate.py did not write {path}: see {selfev}/evaluate.log")
    for t in missing:
        unscorable[t] = missing[t] - scored_in(selfev, t, self_best)

cov = [{"task": t, "asked": len(want[t]), "scored": len(scored[t]), "unscorable": len(unscorable[t]),
        "unscorable_ids": " ".join(sorted({f"{k[0]}:{k[1]}-{k[2]}" for k in unscorable[t]}))} for t in present]
if args.screen:
    from screen_summary import write_screen
    tables = {t: raw_table(ev, t) for t in present}
    for table in tables.values():
        if not os.path.isfile(table):
            sys.exit(f"screen did not write {table}: see {ev}/evaluate.log")
    write_screen(report, refs, best, want, {t: raw_rows(path) for t, path in tables.items()},
                 scored, unscorable, failed, omitted)
    summary_text = f"Interface screen only. See {report}/screen.csv and samples.csv. Use full scoring for reports."
with open(os.path.join(report, "coverage.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(cov[0]))
    w.writeheader()
    w.writerows(cov)
with tempfile.TemporaryDirectory(dir=ev) as tmp:
    done = os.path.join(tmp, "lookup.txt")
    with open(done, "w") as f:
        f.write((SCREEN + " " if args.screen else "") + LOOKUP + "\n")
    os.replace(done, lookup)
print(summary_text)
for c in cov:
    print(f"{c['task']:28s} scored {c['scored']} of {c['asked']}"
          + (f"  ({c['unscorable']} unscorable, even the crystal as an AF3-family model writes it: {c['unscorable_ids']})" if c["unscorable"] else ""))
