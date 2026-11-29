"""Run a project module's ``main()`` with hard guards against eval-partition access.

Usage (from the project folder):
    .venv\\Scripts\\python.exe <this file> voice_auth.training.MODULE [args...]

* An audit hook sees every Python-level file open in this process.
* The audio reader (soundfile, which opens files in C) is wrapped as well.
Any path in an ASVspoof eval partition (CM or ASV, protocols or audio, or
the ASV score files) aborts immediately with exit code 99.

Windows starts multiprocessing workers by re-running this file as
``__mp_main__``. The guards below are installed at module level, so every
worker is guarded too; the experiment itself runs only under
``if __name__ == "__main__"``, so workers never start it again. Modules that
use workers should still check every path before dispatching it
(train_gmm_baseline does).
"""
import importlib
import os
import sys

sys.path.insert(0, os.getcwd())
BLOCKED = ("asvspoof2019_la_eval", ".cm.eval.", ".asv.eval.", "asvspoof2019_la_asv_scores")


def check(path):
    p = os.fsdecode(path).replace("\\", "/").lower()
    if any(b in p for b in BLOCKED):
        print(f"\nBLOCKED: attempted access to evaluation data: {path}", flush=True)
        os._exit(99)


def hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        check(args[0])


sys.addaudithook(hook)
import soundfile  # noqa: E402

for name in ("read", "info"):
    original = getattr(soundfile, name)

    def guarded(file, *a, _original=original, **k):
        if isinstance(file, (str, bytes, os.PathLike)):
            check(file)
        return _original(file, *a, **k)

    setattr(soundfile, name, guarded)

if __name__ == "__main__":
    module = importlib.import_module(sys.argv[1])
    print(f"GUARD: running {sys.argv[1]} with eval-partition guards active (main process and workers)",
          flush=True)
    code = module.main(sys.argv[2:])
    print("GUARD: finished; no evaluation-partition path was opened.", flush=True)
    sys.exit(code)
