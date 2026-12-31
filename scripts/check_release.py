"""Run mandatory Agent tests against an installed wheel outside the checkout."""
import os
import sys
import tempfile
import unittest
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = (
    "test_workflow", "test_goals", "test_dag", "test_canary", "test_services", "test_benchmark",
    "test_engine", "test_api", "test_end_to_end",
)


def main():
    tag = os.environ.get("RELEASE_TAG")
    installed = version("minillm")
    if tag and tag != f"v{installed}":
        sys.exit(f"Tag {tag} does not match installed MiniLLM v{installed}")

    import minillm

    if Path(minillm.__file__).resolve().is_relative_to(ROOT / "minillm"):
        sys.exit("Install the wheel in a clean environment before running release checks")
    print(f"Checking MiniLLM {installed} from {minillm.__file__}", flush=True)
    sys.path.insert(0, str(ROOT / "tests"))
    with tempfile.TemporaryDirectory() as tmp:
        # Worker subprocesses must also import the installed package.
        Path(tmp, "configs").symlink_to(ROOT / "configs")
        previous = Path.cwd()
        try:
            os.chdir(tmp)
            suite = unittest.defaultTestLoader.loadTestsFromNames(SUITES)
            result = unittest.TextTestRunner(verbosity=2).run(suite)
        finally:
            os.chdir(previous)
    if result.skipped:
        sys.exit("Mandatory release tests were skipped")
    return 0 if result.wasSuccessful() and result.testsRun else 1


if __name__ == "__main__":
    sys.exit(main())
