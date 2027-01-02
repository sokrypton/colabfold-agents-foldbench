"""Runs one OpenStructure action for many jobs, each in a process that starts as `ost <action> <args...>` would have it.

Started as `ost ost_worker.py ACTION FD_IN FD_OUT`: OpenStructure's own startup (ost_startup.py) has then run exactly as it does
for an action, and this file runs in the namespace it prepared. It then runs the action script's top-level imports, in the
script's order, and does nothing else. For each job (one JSON line on FD_IN: {"argv": [...]}) it forks: the child executes the
whole action script in a fresh copy of the startup namespace with sys.argv as ost_startup.py sets it, so `if __name__ ==
'__main__'` runs it, and exits with the status `ost` would. Every job therefore starts from the same state, the one a fresh
process has after those imports: no job sees what an earlier one allocated, which matters because OpenStructure orders some of
what it writes (the atoms of a bad angle, for one) by where its objects sit in memory. The reply is one JSON line on FD_OUT:
{"rc": exit status}. The child's stdout and stderr, which FoldBench's subprocess captured and set aside, go where this process's
go (the caller discards them)."""
_base = dict(globals())      # (ost_startup.py's namespace, as the action script would see it)
import ast
import json
import os
import sys

_script = os.path.join(os.path.abspath(os.environ.get("OST_EXEC_DIR", "")), "ost-" + sys.argv[1])
_fin = os.fdopen(int(sys.argv[2]), "r")
_fout = os.fdopen(int(sys.argv[3]), "w")
with open(_script, "rb") as _f:
    _src = _f.read()
_code = compile(_src, _script, "exec")
_imports = [n for n in ast.parse(_src).body if isinstance(n, (ast.Import, ast.ImportFrom))]
exec(compile(ast.Module(body=_imports, type_ignores=[]), _script, "exec"), dict(_base))


def _child(argv):
    rc = 0
    try:
        _fin.close()
        _fout.close()
        sys.argv = [_script, *argv]
        try:
            exec(_code, dict(_base))
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        except BaseException:
            import traceback
            traceback.print_exc()      # (what the interpreter prints for an uncaught exception, then exit status 1)
            rc = 1
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(((rc & 0xFF) or 1) if rc else 0)


for _line in _fin:
    _argv = json.loads(_line)["argv"]
    sys.stdout.flush()
    sys.stderr.flush()
    _pid = os.fork()
    if _pid == 0:
        _child(_argv)
    _, _status = os.waitpid(_pid, 0)
    _rc = os.waitstatus_to_exitcode(_status)
    _fout.write(json.dumps({"rc": _rc}) + "\n")
    _fout.flush()
