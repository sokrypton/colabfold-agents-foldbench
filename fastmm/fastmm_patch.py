"""Swap OpenStructure's bindings.WrappedMMAlign (US-align, OST 2.8.0) for the same code built as libfastmm.so.

ExtractChainInfo below is wrap_tmalign.cc's, line for line. Only OpenStructure 2.8.0 with a 32-bit Real is supported
(supported()); anywhere else install() leaves the built-in function in place and says why on stderr.

FASTMM_CHECK=1 runs both and returns the built-in result. It appends one line a call to FASTMM_LOG: SAME or DIFF when
fastmm computed the result itself, FALLBACK <reason> when it handed the call to the built-in one (mapping, empty, native:
<fastmm_error()>), ERR when it raised. `python fastmm_patch.py --summary LOG` counts them, so a number of SAME calls has its
denominator. Check mode is evidence only: time and keep outputs from a run with checking off."""
import ctypes, os, struct, sys

SUPPORTED = "2.8.0"      # (the wrap_tmalign.cc and USalign/ that build.sh fetches)

_lib = None
_orig = None


class _Res:
    pass


def _real(x):
    """OpenStructure's Real is a 32-bit float: its result structs round US-align's doubles to it."""
    return struct.unpack("f", struct.pack("f", x))[0]


def _extract(chain):
    pos, olcs, rna = [], [], False
    for r in chain.residues:
        olc = r.one_letter_code
        if olc == '?':
            continue
        if r.IsPeptideLinking():
            ca = r.FindAtom("CA")
            if not ca.IsValid():
                continue
            if rna:
                raise RuntimeError("fastmm: peptide and RNA residues in chain " + chain.GetName())
            olcs.append(olc)
            p = ca.GetPos()
            pos.append((p[0], p[1], p[2]))
        elif r.IsNucleotideLinking():
            c3 = r.FindAtom("C3'")
            if not c3.IsValid():
                continue
            if not rna and pos:
                raise RuntimeError("fastmm: peptide and RNA residues in chain " + chain.GetName())
            rna = True
            olcs.append(olc.lower())
            p = c3.GetPos()
            pos.append((p[0], p[1], p[2]))
    return pos, "".join(olcs), rna


def _pack(ent):
    chains = list(ent.chains)
    lens, xyz, seq, rna, names = [], [], [], [], []
    for ch in chains:
        p, s, r = _extract(ch)
        lens.append(len(p))
        for q in p:
            xyz.extend(q)
        seq.append(s)
        rna.append(1 if r else 0)
        names.append(ch.GetName())
    n = len(chains)
    return (n, (ctypes.c_int * n)(*lens), (ctypes.c_double * len(xyz))(*xyz), "".join(seq).encode(),
            (ctypes.c_int * n)(*rna), "\n".join(names).encode()), names


def supported():
    """(True, "") where this module's native code is OpenStructure's own: version 2.8.0, and a Real that is a 32-bit float
    (which _real reproduces). Otherwise (False, why)."""
    try:
        import ost
        import ost.geom
    except Exception as e:
        return False, "OpenStructure does not import (%s)" % e
    v = getattr(ost, "__version__", None) or getattr(ost, "VERSION", None)
    if v != SUPPORTED:
        return False, "OpenStructure %s, not %s" % (v, SUPPORTED)
    if ost.geom.Vec3(0.1, 0, 0)[0] != _real(0.1):
        return False, "OpenStructure's Real is not a 32-bit float"
    return True, ""


def _native(ent1, ent2, fast, mapping):
    """(result, "") from libfastmm, or (None, reason) where the call goes to the built-in function."""
    if mapping:
        return None, "mapping"
    a, n1 = _pack(ent1)
    b, n2 = _pack(ent2)
    if a[0] == 0 or b[0] == 0:
        return None, "empty"
    tm = (ctypes.c_double * 3)()
    alen = ctypes.c_int()
    assign = (ctypes.c_int * max(1, a[0]))()
    rc = _lib.fastmm(*a, *b, int(bool(fast)), tm, ctypes.byref(alen), assign)
    if rc != 0:
        err = (_lib.fastmm_error() or b"").decode("utf-8", "replace")
        return None, "native:" + ("_".join(err.split()) or "rc=%d" % rc)
    r = _Res()
    r.tm_score, r.tm_score_swapped, r.rmsd = _real(tm[0]), _real(tm[1]), _real(tm[2])
    r.aligned_length = alen.value
    r.ent1_mapped_chains = [n1[i] for i in range(a[0]) if assign[i] >= 0]
    r.ent2_mapped_chains = [n2[assign[i]] for i in range(a[0]) if assign[i] >= 0]
    return r, ""


def fast_mmalign(ent1, ent2, fast=False, mapping=None):
    r, _ = _native(ent1, ent2, fast, mapping)
    if r is None:
        return _orig(ent1, ent2, fast, mapping) if mapping else _orig(ent1, ent2, fast)
    return r


def checked(ent1, ent2, fast=False, mapping=None):
    ref = _orig(ent1, ent2, fast, mapping) if mapping else _orig(ent1, ent2, fast)
    try:
        got, why = _native(ent1, ent2, fast, mapping)
        if got is None:
            line = "FALLBACK %s %r" % (why, ref.tm_score)
        else:
            same = (got.tm_score == ref.tm_score and got.tm_score_swapped == ref.tm_score_swapped
                    and got.rmsd == ref.rmsd and got.aligned_length == ref.aligned_length
                    and list(got.ent1_mapped_chains) == list(ref.ent1_mapped_chains)
                    and list(got.ent2_mapped_chains) == list(ref.ent2_mapped_chains))
            line = "%s %r %r %s %s" % ("SAME" if same else "DIFF", ref.tm_score, got.tm_score,
                                      ",".join(ref.ent1_mapped_chains) + ":" + ",".join(ref.ent2_mapped_chains),
                                      ",".join(got.ent1_mapped_chains) + ":" + ",".join(got.ent2_mapped_chains))
    except Exception as e:
        line = "ERR %r %s" % (ref.tm_score, "_".join(("%s: %s" % (type(e).__name__, e)).split()))
    with open(os.environ.get("FASTMM_LOG", "/tmp/fastmm.log"), "a") as f:
        f.write(line + " " + " ".join(sys.argv[1:4]) + "\n")
    return ref


def summary(path):
    """{"SAME": n, "DIFF": n, "ERR": n, "FALLBACK <reason>": n, "calls": n} from a FASTMM_LOG."""
    out = {"calls": 0, "SAME": 0, "DIFF": 0, "ERR": 0}
    with open(path) as f:
        for line in f:
            w = line.split()
            if not w:
                continue
            key = w[0] if w[0] != "FALLBACK" else "FALLBACK " + (w[1] if len(w) > 1 else "?")
            out[key] = out.get(key, 0) + 1
            out["calls"] += 1
    return out


def install(bindings):
    global _lib, _orig
    ok, why = supported()
    if not ok:
        sys.stderr.write("fastmm: %s - OpenStructure's own TM-score is used (same scores, without the speedup)\n" % why)
        return
    _orig = bindings.WrappedMMAlign
    _lib = ctypes.CDLL(os.environ["FASTMM_LIB"])
    _lib.fastmm.restype = ctypes.c_int
    _lib.fastmm_error.restype = ctypes.c_char_p
    bindings.WrappedMMAlign = checked if os.environ.get("FASTMM_CHECK") == "1" else fast_mmalign


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summary":
        for k, v in summary(sys.argv[2]).items():
            print("%-40s %d" % (k, v))
    else:
        sys.exit("usage: python fastmm_patch.py --summary FASTMM_LOG")
