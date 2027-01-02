"""Fold the FoldBench subset with one AF3-family model of colabfold-cuda.

    python3 run.py --data=data --subset=subset.txt --model=openbind0 --run=runs/mine-s60 --seeds=60 --binary=/path/to/cf-af3
           [--settings="--recycles=10 --samples=5 --steps=200"] [-- <more cf-af3 flags, such as --fp8 --approx>]

--settings: 10 recycles, 5 samples and 200 steps unless given, the preprint's settings for OpenBind-0. --settings=--defaults takes the
model's own. Environment variables reach cf-af3 as they are, and those that start with AF3_ or LF_ are written to run.json.
--seeds: these seeds alone; without it, the input's own five.

Writes <run>/pred/<pdb_id>/<pdb_id>.cif and its samples and JSONs, <run>/pred/<pdb_id>/fold.log, and <run>/status.csv (a row a target:
exit status, seconds, tokens). A run skips successful folds and retries the rest; a folder that holds another build or
other settings is refused. The status is "running" until the fold finishes,
"timeout" on timeout, "binary-changed" on a rebuild during a fold and "empty" for exit 0 without a non-empty .cif.
<run>/run.json records the settings, the binary's sha256, the checkout at the start of the run, and the GPU.

All targets are folded in one cf-af3 process (its --batch): the weights are loaded and the GPU started once, and each input is
featurised while the one before it folds. Every output file is the same, byte for byte, as with one process a target (checked on
OpenBind-0, all 150 targets, in order and reversed), and a run takes about half the time. Each target still gets its fold.log, its
row in status.csv (seconds from the previous target's end) and the timeout; the whole log is kept in <run>/batch.log. A target
the batch does not finish (it failed, the process stopped, or no target finished within --timeout) is then folded on its own, so
a failure costs time, never a different result. --no-batch: one process a target throughout, as before.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time


def _to_text(x):
    if x is None:
        return ""
    return x.decode(errors="replace") if isinstance(x, bytes) else x


def _sh(repo, *c):
    try:
        r = subprocess.run(c, capture_output=True, text=True, cwd=repo)
    except OSError:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _gpu(repo):
    import ctypes
    import uuid

    # CUDA ordinals need not match nvidia-smi indices. Use the UUID only
    # to look up the same memory total that existing runs record.
    try:
        driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        device = ctypes.c_int()
        if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0):
            return None
        raw = ctypes.create_string_buffer(16)
        if hasattr(driver, "cuDeviceGetUuid_v2") and not driver.cuDeviceGetUuid_v2(raw, device):
            card = _sh(repo, "nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader",
                       "-i", "GPU-" + str(uuid.UUID(bytes=raw.raw)))
            if card:
                return card

        # A MIG instance has its own UUID and shares its parent's PCI address.
        name = ctypes.create_string_buffer(256)
        total = ctypes.c_size_t()
        if driver.cuDeviceGetName(name, len(name), device):
            return None
        if driver.cuDeviceTotalMem_v2(ctypes.pointer(total), device):
            return None
    except (OSError, AttributeError):
        return None
    return f"{name.value.decode(errors='replace')}, {total.value // (1024 * 1024)} MiB"


def has_output(out):
    return os.path.isfile(out) and os.path.getsize(out) > 0


def clear_stale_outputs(out_dir, pdb_id):
    # Only the generated sample patterns are globs. A run such as run[1] must never match run1.
    out_dir = glob.escape(os.fspath(out_dir))
    pdb_id = glob.escape(pdb_id)
    patterns = (
        f"{pdb_id}.cif",
        f"{pdb_id}_ranking_scores.csv",
        f"{pdb_id}_sample*.cif",
        f"{pdb_id}_seed*_sample*.cif",
        f"{pdb_id}_confidences.json",
        f"{pdb_id}_summary_confidences.json",
        f"{pdb_id}_*_confidences.json",
        f"{pdb_id}_*_summary_confidences.json",
    )
    for pat in patterns:
        for path in glob.glob(os.path.join(out_dir, pat)):
            if os.path.isfile(path):
                os.remove(path)


def fold_batch(args, binary, extra, targets, tokens, folded_ok, record, check_binary):
    """One cf-af3 --batch process over the targets not yet folded. What it leaves unfolded, the caller folds one by one."""
    todo = [t for t in targets if not folded_ok(t)]
    if not todo:
        return
    paths = {t: (os.path.abspath(os.path.join(args.run, "pred", t, f"{t}.cif")),
                 os.path.abspath(os.path.join(args.data, "inputs", t + ".json"))) for t in todo}
    if any(any(c.isspace() for c in p) for ps in paths.values() for p in ps):
        print("--batch: a path has a space in it; folding one target a process", flush=True)
        return
    listing = os.path.abspath(os.path.join(args.run, "batch.txt"))
    with open(listing, "w", encoding="utf-8") as f:
        f.writelines(f"{out} --job={job}\n" for out, job in paths.values())
    for t in todo:
        os.makedirs(os.path.dirname(paths[t][0]), exist_ok=True)
        record(t, "running", "")
        clear_stale_outputs(os.path.dirname(paths[t][0]), t)
    # (the command's order as without --batch: settings, seeds, then the extra flags; a line carries only its output and input)
    cmd = [binary, f"--model={args.model}", *shlex.split(args.settings)] + ([f"--seeds={args.seeds}"] if args.seeds else []) \
        + extra + [f"--batch={listing}"]
    ending = {f"-> {out}": t for t, (out, _) in paths.items()}
    lines, owner = [], {}            # (every line of the log, and for a target the index of its last line)
    done, last = [], time.monotonic()
    start = last
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    except OSError as exc:
        print(f"--batch: could not start {binary} ({exc}); folding one target a process", flush=True)
        return
    q = queue.Queue()

    def read_log():
        with proc.stdout:
            for line in proc.stdout:
                q.put(line)
        q.put(None)

    threading.Thread(target=read_log, daemon=True).start()
    log = open(os.path.join(args.run, "batch.log"), "w", encoding="utf-8")
    log.write(" ".join(cmd) + "\n\n")
    finished = None                  # (a target whose summary line came: its timing line follows)
    timed_out = False
    try:
        while True:
            # A busy log can keep the queue nonempty past the target deadline.
            remaining = args.timeout - (time.monotonic() - last)
            if remaining <= 0:
                raise queue.Empty
            line = q.get(timeout=remaining)
            if line is None:
                # A process can close its output before it exits.
                proc.wait(timeout=max(0, args.timeout - (time.monotonic() - last)))
                break
            log.write(line)
            log.flush()
            lines.append(line)
            text = line.rstrip("\n")
            t = ending.get(text[text.rfind("-> "):]) if "-> " in text else None
            if t is not None and t not in owner:
                finished = t
                owner[t] = len(lines) - 1
                now = time.monotonic()
                check_binary(t)
                if has_output(paths[t][0]):
                    record(t, 0, f"{now - last:.1f}")
                    done.append(t)
                    print(f"[batch {len(done)}/{len(todo)}] {t} ({tokens[t]} tokens): exit 0 in {now - last:.0f} s", flush=True)
                # A target summary starts the next timeout even if this output needs a retry.
                last = now
            elif finished is not None and text.startswith("fold "):
                owner[finished] = len(lines) - 1
                finished = None
    except queue.Empty:
        timed_out = True
        print(f"--batch: no target finished in {args.timeout} s; folding the rest one by one", flush=True)
    except subprocess.TimeoutExpired:
        timed_out = True
        print("--batch: output closed but the process did not exit by the deadline; folding the rest one by one", flush=True)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        log.close()
    # Exit 0 means every line folded (a failed line makes it 1): a target written but whose summary line was not recognised (another
    # build's log) is folded, not folded again. Its outputs were cleared before the batch, so what is there is this batch's.
    if not timed_out and proc.returncode == 0:
        check_binary()
        for t in todo:
            if t not in owner and has_output(paths[t][0]):
                record(t, 0, "")
                done.append(t)
                with open(os.path.join(os.path.dirname(paths[t][0]), "fold.log"), "w", encoding="utf-8") as f:
                    f.write(" ".join(cmd) + "\n\n(this target's lines are in batch.log)\n")
    # Each fold.log: the command, then the lines since the previous target finished (the next input's featurisation can show
    # among them: it runs while this one folds).
    prev = 0
    for t in sorted(owner, key=owner.get):
        with open(os.path.join(os.path.dirname(paths[t][0]), "fold.log"), "w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n\n" + "".join(lines[prev:owner[t] + 1]))
        prev = owner[t] + 1
    print(f"--batch: {len(done)} of {len(todo)} targets folded in {time.monotonic() - start:.0f} s (exit {proc.returncode})", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--subset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--binary", required=True, help="the cf-af3 to test")
    ap.add_argument("--settings", default="--recycles=10 --samples=5 --steps=200")
    ap.add_argument("--seeds", default="", help="these seeds alone (comma-separated), not the input's five")
    ap.add_argument("--timeout", type=int, default=7200, help="seconds a target may take")
    ap.add_argument("--batch", action=argparse.BooleanOptionalAction, default=True,
                    help="fold the targets in one cf-af3 process (the default: the same bytes, faster); --no-batch: one a target")
    args, extra = ap.parse_known_args(argv)
    extra = [a for a in extra if a != "--"]

    binary = os.path.abspath(args.binary)
    repo = os.path.dirname(binary)
    os.makedirs(os.path.join(args.run, "pred"), exist_ok=True)
    with open(binary, "rb") as f:
        original = os.fstat(f.fileno())
        sha = hashlib.sha256(f.read()).hexdigest()

    # Check the file we hashed without reading the whole binary per target.
    def version(st):
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    def check_binary(target=None):
        try:
            if version(os.stat(binary)) == version(original):
                return
        except OSError:
            pass
        if target is not None:
            record(target, "binary-changed", "")
        sys.exit(f"{binary}: binary changed during the run")

    check_binary()
    git_status = _sh(repo, "git", "status", "--porcelain", "--untracked-files=no")
    run_meta = {
        "model": args.model,
        "binary": os.path.basename(binary),      # (names alone, no folders: people post this file)
        "binary_sha256": sha,
        "commit": _sh(repo, "git", "rev-parse", "HEAD"),
        "dirty": None if git_status is None else bool(git_status),
        "gpu": _gpu(repo),
        "seeds": args.seeds or "the input's",
        "settings": args.settings,
        "extra": extra,
        # #2220 and its Ada port can switch QK rank at runtime in a single build.
        "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith(("AF3_", "LF_")) or k == "FG2R_QK16"},
        "subset": os.path.basename(args.subset),
        "batch": args.batch,      # (the same bytes either way, so a run can be resumed with or without it)
    }
    with open(args.subset) as f:
        targets = list(dict.fromkeys(f.read().split()))
    if not targets:
        sys.exit(f"{args.subset}: no targets in it")
    with open(os.path.join(args.data, "manifest.csv"), newline="") as f:
        tokens = {r["pdb_id"]: int(r.get("model_tokens") or r["tokens"]) for r in csv.DictReader(f)}
    missing = set(targets) - tokens.keys()
    if missing:
        sys.exit(f"{args.subset}: targets absent from manifest.csv: {sorted(missing)[:4]}")
    old = {}
    run_json = os.path.join(args.run, "run.json")
    run_meta["targets"] = targets
    if os.path.exists(run_json):      # (a run folder holds one build, one setting: a second one would pass for the first)
        with open(run_json, encoding="utf-8") as f:
            old = json.load(f)
        changed = [k for k in ("model", "binary_sha256", "gpu", "seeds", "settings", "extra", "env") if old.get(k) != run_meta[k]]
        if changed:
            sys.exit(f"{args.run} holds another run (different " + ", ".join(changed) + "): give this one its own --run folder")
        # The same binary can outlive its checkout. A retry or extension still belongs to the original run.
        run_meta["commit"] = old.get("commit")
        run_meta["dirty"] = old.get("dirty")
        run_meta["targets"] = list(dict.fromkeys(old.get("targets", []) + targets))      # (the smoke list first, then all)
    status_path = os.path.join(args.run, "status.csv")
    if os.path.exists(status_path):
        with open(status_path, newline="") as f:
            status = {r["pdb_id"]: r for r in csv.DictReader(f)}
    else:
        status = {}
    def folded_ok(t):
        out = os.path.join(args.run, "pred", t, f"{t}.cif")
        return has_output(out) and (t not in status or str(status[t]["exit"]) == "0")

    # A resume can point at a different copy of the data. Check the bytes before
    # skipping completed folds or invalidating scores, including on a subset extension.
    hashes = old.get("input_sha256", {})
    requested = set(targets)
    for t in run_meta["targets"]:
        path = os.path.join(args.data, "inputs", t + ".json")
        if t not in requested and (t not in hashes or not os.path.exists(path)):
            continue  # A partial copy need not contain the rest of the panel.
        if t not in hashes and folded_ok(t):
            continue  # We cannot infer what produced an older prediction.
        try:
            with open(path, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
        except OSError as exc:
            sys.exit(f"{t}: cannot read input: {exc}")
        if t in hashes and hashes[t] != digest:
            sys.exit(f"{t}: input changed, use a new --run folder")
        hashes[t] = digest
    if hashes:
        run_meta["input_sha256"] = hashes

    # A no-op must not relabel existing predictions with a later checkout.
    if old.get("targets") == run_meta["targets"] and all(folded_ok(t) for t in targets):
        print(f"{len(targets)} of {len(targets)} targets folded")
        sys.exit(0)

    # A previous score may cover a smaller list or an earlier attempt.
    # Mark it pending before exposing any new requests or changing a fold.
    # Both comparison tools reject an empty marker. Keep run.py standalone.
    for ev in (os.path.join(args.run, "eval"), os.path.join(args.run, "screen", "eval")):
        if not os.path.isdir(ev):
            continue
        lookup = os.path.join(ev, "lookup.txt")
        with open(lookup + ".part", "w"):
            pass
        os.replace(lookup + ".part", lookup)
    with open(run_json + ".part", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=1)
    os.replace(run_json + ".part", run_json)

    def record(pdb_id, code, seconds):
        status[pdb_id] = {"pdb_id": pdb_id, "exit": code, "seconds": seconds, "tokens": tokens[pdb_id]}
        target_set = set(targets)
        with open(status_path + ".part", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["pdb_id", "exit", "seconds", "tokens"])
            w.writeheader()
            w.writerows(status[t] for t in dict.fromkeys(targets) if t in status)
            w.writerows(r for t, r in status.items() if t not in target_set)
        os.replace(status_path + ".part", status_path)

    if args.batch:
        fold_batch(args, binary, extra, targets, tokens, folded_ok, record, check_binary)

    for n, pdb_id in enumerate(targets, 1):
        out_dir = os.path.join(args.run, "pred", pdb_id)
        out = os.path.join(out_dir, f"{pdb_id}.cif")
        if folded_ok(pdb_id):
            continue
        check_binary()
        os.makedirs(out_dir, exist_ok=True)
        # A fold can write outputs before failing. None may stand in for the next attempt.
        record(pdb_id, "running", "")
        clear_stale_outputs(out_dir, pdb_id)
        cmd = [binary, f"--model={args.model}", f"--job={os.path.join(args.data, 'inputs', pdb_id + '.json')}",
               *shlex.split(args.settings), f"--out={out}"] + ([f"--seeds={args.seeds}"] if args.seeds else []) + extra
        t0 = time.time()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
            code, log = r.returncode, r.stdout + r.stderr
        except subprocess.TimeoutExpired as e:
            code, log = "timeout", _to_text(e.stdout) + _to_text(e.stderr)
        secs = time.time() - t0
        with open(os.path.join(out_dir, "fold.log"), "w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n\n" + log)
        check_binary(pdb_id)
        if code == 0 and not has_output(out):
            code = "empty"
        last = log.strip().splitlines()[-1] if log.strip() else ""
        print(f"[{n}/{len(targets)}] {pdb_id} ({tokens[pdb_id]} tokens): exit {code} in {secs:.0f} s"
              + ("" if code == 0 else f"  {last[:200]}"), flush=True)
        record(pdb_id, code, f"{secs:.1f}")
    done = sum(1 for t in targets if folded_ok(t))
    print(f"{done} of {len(targets)} targets folded")
    sys.exit(0 if done == len(targets) else 1)


if __name__ == "__main__":
    main()
