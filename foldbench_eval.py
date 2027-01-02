"""FoldBench's evaluate.py with one correction: which DockQ belongs to an interface. Started by score.py, inside FoldBench's folder.

OpenStructure lists an interface as (reference chain, reference chain, model chain, model chain). FoldBench at 4273f68 looked for the two
reference chains among all four names and kept the last hit, so in a complex of several chains an interface could be given another one's
score. FoldBench corrected it on December 7, 2026 (commit 9eb9e9a1, its issue #21); this is that correction alone, so that the rest of
the evaluation stays what the older scores were made with. LOOKUP is written beside the tables, and compare.py and pool.py refuse to
set runs scored with and without it side by side. The optional interface screen uses the same lookup with a
separate marker and omits structure metrics that are not needed for DockQ."""
from decimal import Decimal, InvalidOperation
from functools import partial
import importlib
import json
import math
import os
import runpy
import sys

LOOKUP = "reference pair (FoldBench 9eb9e9a1)"
PENDING = "scoring in progress"
SCREEN = "dockq-screen-v1"
DOCKQ_TASKS = ("interface_protein_dna", "interface_protein_rna")


def interface_key(x):
    return (x["pdb_id"], x.get("interface_chain_id_1", x.get("native_chain_id_1", x.get("chain_id", ""))),
            x.get("interface_chain_id_2", x.get("native_chain_id_2", x.get("chain_id", ""))))


def _score_key(raw):
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return math.inf
    return -v if math.isfinite(v) else math.inf


def integer_id(row, field):
    # Keep the CSV number syntax and finite range, but check and convert the original
    # digits. Rounding through float can merge distinct IDs even before truncation.
    raw = row[field]
    try:
        value = Decimal(raw)
        if math.isfinite(float(raw)) and value == value.to_integral_value():
            return int(value)
    except (InvalidOperation, TypeError, ValueError):
        pass
    raise ValueError(f"{row['pdb_id']}: expected an integer {field}, got {raw!r}")


def sample_id(row):
    return integer_id(row, "seed"), integer_id(row, "sample")


def top_samples(rows):
    """Choose once per target, before any missing interface or metric can remove a sample."""
    best, rankings = {}, {}
    for r in rows:
        target = r["pdb_id"]
        seed, sample = sample_id(r)
        score = _score_key(r["ranking_score"])
        key = (target, seed, sample)
        if key in rankings and rankings[key] != score:
            raise ValueError(f"conflicting ranking_score for {key}")
        rankings[key] = score
        rank = score, seed, sample
        if target not in best or rank < best[target]:
            best[target] = rank
    unranked = sorted(t for t, rank in best.items() if rank[0] == math.inf)
    for t in unranked:
        del best[t]
    return {t: rank[1:] for t, rank in best.items()}, unranked


def top_rows(rows, best):
    for row in rows:
        if row["pdb_id"] in best and sample_id(row) == best[row["pdb_id"]]:
            yield row


def get_structure_value(output_path, native_chain_id_1, native_chain_id_2, *, screen=False):
    dockq = irmsd = lrmsd = None
    try:
        with open(output_path) as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"FileNotFoundError: {output_path}")
        return (None,) * 8
    for i, names in enumerate(data["dockq_interfaces"]):
        if set(names[:2]) == {native_chain_id_1, native_chain_id_2}:
            dockq, irmsd, lrmsd = data["dockq"][i], data["irmsd"][i], data["lrmsd"][i]
            break
    if screen:
        return dockq, irmsd, lrmsd, len(data["dockq"]), None, None, None, None
    return dockq, irmsd, lrmsd, len(data["dockq"]), data["lddt"], data["tm_score"], data["oligo_gdtts"], data["rmsd"]


def screen_command(command):
    """Only the structure command of FoldBench 4273f68. Leave the ligand command alone."""
    expected = ("ost compare-structures -m {model_file} -r {reference_file} -o {output_path} "
                "--fault-tolerant --min-pep-length 4 --min-nuc-length 4 --lddt --rigid-scores --tm-score --dockq")
    if not isinstance(command, str) or command.replace("\\\n", " ").split() != expected.split():
        sys.exit("unrecognized FoldBench OST_COMPARE_STRUCTURE for --screen")
    return command.replace("--lddt", "").replace("--rigid-scores", "").replace("--tm-score", "")


def comparisons_first(ost, workers, skip_ost=()):
    """Make every OpenStructure comparison evaluate.py will ask for, each once, before it runs.

    evaluate.py takes the target types one after another, each in its own pool, and submits a comparison for every interface of
    every sample: a complex with three interfaces runs the same comparison three times at once, into the same file, and each type
    waits for its slowest target before the next starts. Here evaluate.py runs first with a stand-in for eval_by_ost that only
    collects what it would be given (the same rows, so the same file names); each distinct comparison then runs once, the largest
    first, in one pool, through FoldBench's own ost_evaluation (the same command). evaluate.py itself then runs as before and finds
    them made: ost_evaluation skips a comparison whose file exists, as it does for a run scored before."""
    import concurrent.futures
    import evaluation      # (the package: its eval_by_ost and eval_by_dockqv2 are the functions evaluate.py imports)
    real = evaluation.eval_by_ost, evaluation.eval_by_dockqv2
    jobs = {}

    def collect(target_df, target_type, evaluation_dir, ground_truth_dir, max_workers=64):
        detail = os.path.join(evaluation_dir, "detail")
        os.makedirs(detail, exist_ok=True)
        mode = "ligand" if target_type == "interface_protein_ligand" else "structure"      # (eval_by_ost's own choice)
        for _, row in target_df.iterrows():
            out = f'{detail}/{row["pdb_id"]}_{row["seed"]}_{row["sample"]}_{mode}_ost.json'
            jobs.setdefault(out, (row, ground_truth_dir, detail, mode))

    evaluation.eval_by_ost, evaluation.eval_by_dockqv2 = capped(collect, workers, skip_ost), lambda *a, **k: None
    try:
        runpy.run_path("evaluate.py", run_name="__main__")
    finally:
        evaluation.eval_by_ost, evaluation.eval_by_dockqv2 = real

    def size(job):
        try:
            return os.path.getsize(job[0]["prediction_path"])
        except (OSError, TypeError, ValueError):
            return 0
    todo = sorted(((out, j) for out, j in jobs.items() if not os.path.exists(out)), key=lambda oj: size(oj[1]), reverse=True)
    real_evaluate = getattr(ost, "evaluate_structure", None)
    procs = OstWorkers(workers) if todo and callable(real_evaluate) and \
        os.environ.get("FOLDBENCH_OST_WORKERS", "1") != "0" else None
    if procs:
        ost.evaluate_structure = worker_evaluate_structure(ost, real_evaluate, procs)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for f in [pool.submit(ost.ost_evaluation, j) for _, j in todo]:
                try:
                    f.result()
                except Exception:      # (evaluate.py meets the same input next and reports it its own way)
                    pass
    finally:
        if procs:
            ost.evaluate_structure = real_evaluate
            procs.close()
    made = sum(os.path.exists(out) for out, _ in todo)
    print(f"comparisons made first: {made} of {len(jobs)} ({len(jobs) - len(todo)} made before, {len(todo)} attempted, "
          f"{len(todo) - made} without output: evaluate.py tries those again)", flush=True)


class OstWorkers:
    """OpenStructure processes that stay up (ost_worker.py beside this file), so that a comparison does not pay OpenStructure's
    start (about 0.6 s of the 1.1 s the smallest comparison takes). One per action and pool thread, started when first needed;
    each forks a fresh child for every comparison (see ost_worker.py)."""
    def __init__(self, n):
        import threading
        self.n, self.free, self.all, self.lock = n, {}, [], threading.Lock()
        self.path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ost_worker.py")

    def _queue(self, action):
        import queue
        with self.lock:
            q = self.free.get(action)
            if q is None:
                q = self.free[action] = queue.Queue()
                for _ in range(self.n):
                    q.put(None)      # (a slot whose process starts on first use)
            return q

    def _start(self, action):
        import subprocess
        r_job, w_job = os.pipe()
        try:
            r_rc, w_rc = os.pipe()
        except BaseException:
            os.close(r_job)
            os.close(w_job)
            raise
        try:
            p = subprocess.Popen(["ost", self.path, action, str(r_job), str(w_rc)], pass_fds=(r_job, w_rc), stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except BaseException:        # (no worker: all four ends closed here, so a retry does not leak them - KITE)
            for fd in (r_job, w_job, r_rc, w_rc):
                os.close(fd)
            raise
        os.close(r_job)
        os.close(w_rc)
        w = (p, os.fdopen(w_job, "w"), os.fdopen(r_rc, "r"))
        with self.lock:
            self.all.append(w)
        return w

    def run(self, action, argv):
        q = self._queue(action)
        w = q.get()
        try:
            if w is None:
                w = self._start(action)
        except BaseException:
            q.put(None)
            raise
        p, jobs, rcs = w
        try:
            jobs.write(json.dumps({"argv": argv}) + "\n")
            jobs.flush()
            line = rcs.readline()
            if not line:
                raise RuntimeError(f"OpenStructure worker ended (exit {p.wait()})")
            rc = json.loads(line)["rc"]
        except BaseException:
            self._stop(w)
            q.put(None)
            raise
        q.put(w)
        return rc

    def _stop(self, w):
        p, jobs, rcs = w
        for f in (jobs, rcs):
            try:
                f.close()
            except OSError:
                pass
        if p.poll() is None:
            p.kill()
        p.wait()

    def close(self):
        for w in self.all:
            self._stop(w)


_UNSAFE = set("#*?[]$`'\"\\|&;<>(){}~!")


def worker_evaluate_structure(ost, real, pool):
    """FoldBench's evaluate_structure with the comparison run in a worker. The command is the one FoldBench formats; it goes to a
    worker only when bash and the ost launcher would pass its words unchanged (no quoting, expansion or '#', which the launcher
    splits on). Anything else, and a worker that fails, takes FoldBench's own subprocess, which then decides the result."""
    import shlex
    import subprocess

    def evaluate_structure(pred, reference, outdir, executable="/bin/bash", mode="ligand"):
        template = {"ligand": getattr(ost, "OST_COMPARE_LIGAND_STRUCTURE", None),
                    "structure": getattr(ost, "OST_COMPARE_STRUCTURE", None)}.get(mode)
        if template is not None and executable == "/bin/bash":
            cmd = template.format(model_file=str(pred), reference_file=str(reference), output_path=os.path.join(outdir))
            flat = cmd.replace("\\\n", " ")
            words = flat.split()
            if len(words) > 2 and words[0] == "ost" and not (_UNSAFE & set(flat)) and shlex.split(flat) == words:
                try:
                    rc = pool.run(words[1], words[2:])
                    return subprocess.CompletedProcess(cmd, rc, b"", b"")
                except Exception:
                    pass
        return real(pred, reference, outdir, executable=executable, mode=mode)
    return evaluate_structure


def residue_minima(real):
    """DockQ v2's atom_distances_to_residue_distances (operations_nocy.py, the one it runs when its Cython module does not
    load, as on Linux) without its loop over every pair of residues: the least atom distance of each residue pair, taken with
    np.minimum.reduceat over the rows, then the columns. A least value does not depend on the order it is taken in, so the
    matrix is the same number for number (NaN included: np.minimum keeps it, as .min() does), in the float64 matrix the loop
    fills. Used only when every residue has atoms and the counts add up to the distance matrix exactly; anything else goes to
    DockQ's own loop, which then decides what happens."""
    import numpy as np

    def atom_distances_to_residue_distances(atom_distances, atoms_per_res1, atoms_per_res2):
        try:
            d = atom_distances
            n1 = np.asarray(atoms_per_res1)
            n2 = np.asarray(atoms_per_res2)
            ok = (isinstance(d, np.ndarray) and d.ndim == 2 and n1.ndim == 1 and n2.ndim == 1 and len(n1) and len(n2)
                  and n1.dtype.kind in "iu" and n2.dtype.kind in "iu" and (n1 > 0).all() and (n2 > 0).all()
                  and int(n1.sum()) == d.shape[0] and int(n2.sum()) == d.shape[1])
        except Exception:
            ok = False
        if not ok:
            return real(atom_distances, atoms_per_res1, atoms_per_res2)
        # (the starts as np.intp: an unsigned count's cumsum is uint64, and [0] with it would make float64 indices, which
        # reduceat rejects - KITE, WARP)
        s1 = np.zeros(len(n1), dtype=np.intp)
        s2 = np.zeros(len(n2), dtype=np.intp)
        np.cumsum(n1[:-1], dtype=np.intp, out=s1[1:])
        np.cumsum(n2[:-1], dtype=np.intp, out=s2[1:])
        return np.minimum.reduceat(np.minimum.reduceat(d, s1, axis=0), s2, axis=1).astype(np.float64)
    return atom_distances_to_residue_distances


_DQ_KEPT = {}


def _dockq_group(name, tasks):
    """Rows of one target, in the order given, through FoldBench's own process_single_case, with each mmCIF file tokenized once
    per pool process. Tokenizing (Biopython's MMCIF2Dict) is most of a row's time, and FoldBench tokenizes the model and
    the ground truth again for every interface of every sample. What MMCIF2Dict makes of a file is kept, and every
    parse gets its own copy of it (a new dictionary with new lists of the same strings): DockQ's parser then builds the
    structure from it as it always does. What process_single_case returns is kept in row order."""
    import copy
    import io
    dq = sys.modules[name]
    dockq = sys.modules[dq.load_PDB.__module__]
    parsers = sys.modules[dockq.MMCIFParser.__module__]
    real, real_pdb = parsers.MMCIF2Dict, dockq.PDBParser

    def file_key(handle):
        if not (type(handle) is io.TextIOWrapper and isinstance(getattr(handle, "name", None), str) and handle.tell() == 0):
            return None
        st = os.fstat(handle.fileno())
        return (handle.name, st.st_size, st.st_mtime_ns, st.st_ino)

    class PDBParser(real_pdb):
        # (load_PDB tries each file as PDB first; for an mmCIF file that raises, the same way every time, and load_PDB
        # goes on to the mmCIF parser. The exception a file raised is kept, and a copy raised again for that file.)
        def get_structure(self, *args, **kwargs):
            key = file_key(args[1]) if len(args) > 1 else None
            if key is not None and ("pdb",) + key in _DQ_KEPT:
                raise copy.copy(_DQ_KEPT[("pdb",) + key])
            try:
                return super().get_structure(*args, **kwargs)
            except Exception as e:
                if key is not None:
                    _DQ_KEPT[("pdb",) + key] = copy.copy(e)     # (a copy: no traceback, so no parser frames kept)
                raise

    def MMCIF2Dict(filename):
        key = file_key(filename)
        if key is None:
            return real(filename)
        if key not in _DQ_KEPT:
            while sum(len(k) == 4 for k in _DQ_KEPT) >= 8:
                del _DQ_KEPT[next(k for k in _DQ_KEPT if len(k) == 4)]
            _DQ_KEPT[key] = real(filename)
        d = real.__new__(real)
        for k, v in _DQ_KEPT[key].items():
            dict.__setitem__(d, k, list(v) if type(v) is list else v)
        return d
    parsers.MMCIF2Dict, dockq.PDBParser = MMCIF2Dict, PDBParser
    try:
        return [dq.process_single_case(t) for t in tasks]
    finally:
        parsers.MMCIF2Dict, dockq.PDBParser = real, real_pdb


def grouped_dockqv2(dq, workers):
    """FoldBench's eval_by_dockqv2 (evaluation/eval_by_dockqv2.py) with the rows of one target in few tasks: tokenizing the two
    mmCIF files is most of a row's time, and FoldBench tokenizes both again for every interface of every sample. Everything else is
    FoldBench's: the detail folder, the mode, process_single_case for each row, and the table, whose rows come in the order the
    tasks finish, as FoldBench's do."""
    import concurrent.futures
    import pandas as pd

    def eval_by_dockqv2(target_df, interface_type, evaluation_dir, ground_truth_dir, max_workers=None):
        detail_path = os.path.join(evaluation_dir, "detail")
        if not os.path.exists(detail_path):
            os.makedirs(detail_path)
        mode = ""
        if interface_type in ["interface_protein_dna", "interface_protein_rna"]:
            mode = "structure"
        elif interface_type == "ligand":
            mode = "ligand"
        groups = {}
        for _, row in target_df.iterrows():
            groups.setdefault(row["pdb_id"], []).append((row, ground_truth_dir, detail_path, mode))
        # A target's rows sample by sample (one model file, every interface in it), cut into tasks of at most a
        # 4*workers-th of all rows, so the pool stays even; the biggest structures (by ground-truth file size) go first.
        size = max(1, math.ceil(len(target_df) / (4 * (workers or os.cpu_count() or 1))))
        order = []
        for pdb_id, g in groups.items():
            try:
                weight = os.path.getsize(os.path.join(ground_truth_dir, f"{pdb_id}.cif"))
            except (OSError, TypeError):
                weight = 0
            g = [t for _, t in sorted(enumerate(g), key=lambda it: (str(it[1][0]["sample"]), it[0]))]
            order += [(weight * len(g[i:i + size]), g[i:i + size]) for i in range(0, len(g), size)]
        order = [g for _, g in sorted(order, key=lambda wg: wg[0], reverse=True)]
        results, failed = [], []
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_dockq_group, dq.__name__, g): g for g in order}
            for f in concurrent.futures.as_completed(futures):
                try:
                    results.extend(r for r in f.result() if r is not None)
                except Exception:
                    failed.extend(futures[f])
        if failed:      # (a target whose task failed as a whole: its rows go through FoldBench's own one-row tasks)
            print(f"grouped DockQ failed for {len(failed)} rows: running them one by one as FoldBench does", flush=True)
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(dq.process_single_case, t): t for t in failed}
                for f in concurrent.futures.as_completed(futures):
                    try:
                        r = f.result()
                        if r is not None:
                            results.append(r)
                    except Exception:      # (FoldBench prints a failed task and goes on without it)
                        import traceback
                        print(f"Error occurred for task: {futures[f]}")
                        print(traceback.format_exc())
        print(f"Total results for {interface_type}: {len(results)}")
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(evaluation_dir, "raw", f"{interface_type}_dockqv2.csv"), index=False)
    return eval_by_dockqv2


def capped(fn, workers, skip=()):
    """FoldBench's eval_by_ost or eval_by_dockqv2 with FOLDBENCH_WORKERS (or one per CPU) as its pool size, in place of its own
    default of 64 or 32: a comparison the first pass could not make is tried again there, and every one of those at once."""
    def call(target_df, target_type, evaluation_dir, ground_truth_dir, max_workers=None):
        if target_type in skip:
            return
        return fn(target_df, target_type, evaluation_dir, ground_truth_dir, max_workers=workers)
    return call


if __name__ == "__main__":
    sys.path[0] = os.getcwd()
    ost = importlib.import_module("evaluation.eval_by_ost")      # (the module: the package names a function the same)
    if not callable(getattr(ost, "get_structure_value", None)):
        sys.exit("evaluation/eval_by_ost.py has no get_structure_value: not the FoldBench this kit was made for")
    screen = sys.argv[1:2] == ["--screen"]
    skip_ost = DOCKQ_TASKS if screen else ()
    if screen:
        sys.argv.pop(1)
        # A hand invocation must not leave reduced detail files in the full algorithm's cache.
        algorithms = [v for k, v in zip(sys.argv, sys.argv[1:]) if k == "--algorithm_name"]
        if algorithms != ["screen"] or any(s.startswith("--algorithm_name=") for s in sys.argv):
            sys.exit("--screen requires a separate --algorithm_name screen")
        ost.OST_COMPARE_STRUCTURE = screen_command(getattr(ost, "OST_COMPARE_STRUCTURE", None))
        ost.get_structure_value = partial(get_structure_value, screen=True)
    else:
        ost.get_structure_value = get_structure_value
    sys.argv = ["evaluate.py", *sys.argv[1:]]
    workers = int(os.environ.get("FOLDBENCH_WORKERS", "0")) or \
        (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    evaluation = sys.modules.get("evaluation")
    if callable(getattr(evaluation, "eval_by_ost", None)) and callable(getattr(evaluation, "eval_by_dockqv2", None)):
        if os.environ.get("FOLDBENCH_COMPARISONS_FIRST", "1") != "0" and callable(getattr(ost, "ost_evaluation", None)):
            comparisons_first(ost, workers, skip_ost)
        evaluation.eval_by_ost = capped(evaluation.eval_by_ost, workers, skip_ost)
        # (the pool's processes find _dockq_group by module name; evaluate.py, run below, takes over the name __main__)
        sys.modules.setdefault("foldbench_eval", sys.modules[__name__])
        _dockq_group.__module__ = "foldbench_eval"
        dq = sys.modules.get("evaluation.eval_by_dockqv2")
        if os.environ.get("FOLDBENCH_DOCKQ_GROUPED", "1") != "0" and dq is not None and \
                callable(getattr(dq, "process_single_case", None)) and \
                callable(getattr(getattr(sys.modules.get(getattr(getattr(dq, "load_PDB", None), "__module__", "")), "MMCIFParser", None), "get_structure", None)) and \
                callable(getattr(getattr(sys.modules.get(getattr(getattr(dq, "load_PDB", None), "__module__", "")), "PDBParser", None), "get_structure", None)):
            evaluation.eval_by_dockqv2 = capped(grouped_dockqv2(dq, workers), workers)
        else:
            evaluation.eval_by_dockqv2 = capped(evaluation.eval_by_dockqv2, workers)
    elif screen:
        sys.exit("--screen requires FoldBench's eval_by_ost and eval_by_dockqv2")
    nocy = sys.modules.get("evaluation.DockQv2.operations_nocy")
    if nocy is not None and callable(getattr(nocy, "atom_distances_to_residue_distances", None)) and \
            os.environ.get("FOLDBENCH_DOCKQ_MINIMA", "1") != "0":
        nocy.atom_distances_to_residue_distances = residue_minima(nocy.atom_distances_to_residue_distances)
    runpy.run_path("evaluate.py", run_name="__main__")
