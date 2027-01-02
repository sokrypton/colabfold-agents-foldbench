"""Edge cases of the fast-scoring parts (#45): DockQ's residue minima, OpenStructure worker startup, fastmm's check mode."""
import os
import sys
import tempfile
import unittest

try:
    from . import foldbench_eval as fb
except ImportError:
    import foldbench_eval as fb
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fastmm"))
import fastmm_patch  # noqa: E402


def _loop(d, n1, n2):
    """DockQ's own loop (operations_nocy.atom_distances_to_residue_distances), the reference."""
    import numpy as np
    out = np.zeros((len(n1), len(n2)))
    i0 = 0
    for i, a in enumerate(n1):
        j0 = 0
        for j, b in enumerate(n2):
            out[i, j] = d[i0:i0 + a, j0:j0 + b].min()
            j0 += b
        i0 += a
    return out


class ResidueMinimaTests(unittest.TestCase):
    def test_every_integer_count_type(self):
        import numpy as np
        rng = np.random.default_rng(7)
        d = rng.random((4, 6)).astype(np.float32)
        d[1, 2] = np.nan
        called = []
        f = fb.residue_minima(lambda *a: called.append(a))
        for t in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64):
            n1, n2 = np.array([1, 2, 1], dtype=t), np.array([3, 1, 2], dtype=t)
            got = f(d, n1, n2)
            np.testing.assert_array_equal(got, _loop(d, n1.astype(int), n2.astype(int)), err_msg=str(t))
            self.assertEqual(got.dtype, np.float64)
        self.assertEqual(called, [])

    def test_counts_that_do_not_add_up_go_to_dockq(self):
        import numpy as np
        d = np.zeros((3, 3))
        called = []
        f = fb.residue_minima(lambda *a: called.append(a) or "dockq")
        self.assertEqual(f(d, np.array([2, 2]), np.array([3])), "dockq")
        self.assertEqual(f(d, np.array([3, 0]), np.array([3])), "dockq")
        self.assertEqual(len(called), 2)


class WorkerStartupTests(unittest.TestCase):
    def test_failed_start_closes_its_pipes(self):
        import subprocess
        fd_dir = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
        real = subprocess.Popen

        def boom(*a, **k):
            raise OSError("no ost here")
        subprocess.Popen = boom
        try:
            w = fb.OstWorkers(1)
            before = len(os.listdir(fd_dir))
            for _ in range(3):
                with self.assertRaises(OSError):
                    w.run("compare", ["x"])
            self.assertEqual(len(os.listdir(fd_dir)), before)
        finally:
            subprocess.Popen = real


class _Atom:
    def __init__(self, ok=True): self.ok = ok
    def IsValid(self): return self.ok
    def GetPos(self): return (1.0, 2.0, 3.0)


class _Residue:
    one_letter_code = "A"
    def IsPeptideLinking(self): return True
    def IsNucleotideLinking(self): return False
    def FindAtom(self, name): return _Atom()


class _Chain:
    def __init__(self, name, n): self.name, self.residues = name, [_Residue() for _ in range(n)]
    def GetName(self): return self.name


class _Ent:
    def __init__(self, *chains): self.chains = list(chains)


class _Res:
    def __init__(self, tm):
        self.tm_score, self.tm_score_swapped, self.rmsd, self.aligned_length = tm, tm, 0.0, 1
        self.ent1_mapped_chains, self.ent2_mapped_chains = ["A"], ["A"]


class _Lib:
    """libfastmm stand-in: rc 0 with TM-score 0.5 and chain 0 on chain 0, or a failure with its reason."""
    def __init__(self, rc=0, err=b""): self.rc, self.err = rc, err

    def fastmm(self, *a):
        tm, alen, assign = a[-3], a[-2], a[-1]
        if self.rc == 0:
            tm[0] = tm[1] = 0.5
            tm[2] = 0.0
            alen._obj.value = 1
            assign[0] = 0
        return self.rc

    def fastmm_error(self): return self.err


class FastmmCheckTests(unittest.TestCase):
    def setUp(self):
        self.saved = fastmm_patch._lib, fastmm_patch._orig
        fastmm_patch._orig = lambda e1, e2, fast=False, mapping=None: _Res(fastmm_patch._real(0.5))
        self.log = tempfile.NamedTemporaryFile("w", delete=False, suffix=".log").name
        os.environ["FASTMM_LOG"] = self.log

    def tearDown(self):
        fastmm_patch._lib, fastmm_patch._orig = self.saved
        os.environ.pop("FASTMM_LOG", None)
        os.remove(self.log)

    def test_every_call_is_counted_with_its_reason(self):
        a, b = _Ent(_Chain("A", 3)), _Ent(_Chain("A", 3))
        fastmm_patch._lib = _Lib()
        fastmm_patch.checked(a, b)                                  # computed natively, agrees
        fastmm_patch.checked(a, b, mapping={"A": "A"})              # a mapping: the built-in one
        fastmm_patch.checked(_Ent(), b)                             # no chains: the built-in one
        fastmm_patch._lib = _Lib(rc=1, err=b"too many chains")
        fastmm_patch.checked(a, b)                                  # the intentional native fallback
        fastmm_patch._orig = lambda e1, e2, fast=False, mapping=None: _Res(0.25)
        fastmm_patch._lib = _Lib()
        fastmm_patch.checked(a, b)                                  # a disagreement
        got = fastmm_patch.summary(self.log)
        self.assertEqual(got, {"calls": 5, "SAME": 1, "DIFF": 1, "ERR": 0, "FALLBACK mapping": 1, "FALLBACK empty": 1,
                               "FALLBACK native:too_many_chains": 1})

    def test_fallbacks_return_the_builtin_result(self):
        a, b = _Ent(_Chain("A", 3)), _Ent(_Chain("A", 3))
        fastmm_patch._lib = _Lib(rc=2, err=b"")
        fastmm_patch._orig = lambda e1, e2, fast=False, mapping=None: "builtin"
        self.assertEqual(fastmm_patch.fast_mmalign(a, b), "builtin")
        self.assertEqual(fastmm_patch.fast_mmalign(_Ent(), b), "builtin")
        self.assertEqual(fastmm_patch.fast_mmalign(a, b, mapping={"A": "A"}), "builtin")
        self.assertEqual(fastmm_patch._native(a, b, False, None), (None, "native:rc=2"))


class CmpDetailTests(unittest.TestCase):
    def test_unordered_fields_keep_duplicates_and_others_keep_order(self):
        try:
            from . import cmp_detail
        except ImportError:
            import cmp_detail
        k = cmp_detail.UNORDERED
        self.assertTrue(cmp_detail.equal({"bs_ref_res": ["A.1", "A.2"]}, {"bs_ref_res": ["A.2", "A.1"]}, k))
        self.assertFalse(cmp_detail.equal({"bs_ref_res": ["A.1", "A.1", "A.2"]}, {"bs_ref_res": ["A.1", "A.2", "A.2"]}, k))
        self.assertFalse(cmp_detail.equal({"chain_mapping": ["A", "B"]}, {"chain_mapping": ["B", "A"]}, k))
        self.assertTrue(cmp_detail.equal({"p": "/x/runs/a/y"}, {"p": "/x/runs/b/y"}, k))
        self.assertFalse(cmp_detail.equal({"v": 1}, {"v": 1.0}, k))


if __name__ == "__main__":
    unittest.main()
