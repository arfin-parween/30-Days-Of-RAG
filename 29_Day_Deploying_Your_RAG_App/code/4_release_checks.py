"""Day 29, script 4: the checks a change must pass before it's deployed. No LLM.

    1. quality    Day 21's regression gate: no retrieval metric worse than the baseline
    2. security   Day 28's security scorecard: every attack blocked, no false alarms
    3. api        the API tests in code/tests (auth, access, validation, errors)

The first two are the Day 21 and Day 28 scripts, run with this day's ask_my_docs package,
so they check the code you're about to deploy. Exits with code 1 if any check fails:
that's what makes it usable in CI (ci/rag-checks.yml) and before `docker build`.

Run from the repo root:
    python 29_Day_Deploying_Your_RAG_App/code/4_release_checks.py
    python 29_Day_Deploying_Your_RAG_App/code/4_release_checks.py --only security api
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CHECKS = {
    "quality": REPO / "21_Day_Review_Ask_My_Docs_v2" / "code" / "2_regression_gate.py",
    "security": REPO / "28_Day_RAG_Security" / "code" / "3_security_scorecard.py",
}
# runpy runs the older script without putting its own folder first on sys.path, so
# "import ask_my_docs" finds this day's package (HERE), not the copy next to the script
RUN = "import runpy, sys; sys.path.insert(0, sys.argv[1]); sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')"


def run(name: str) -> tuple[bool, float, str]:
    if name == "api":
        command = [sys.executable, "-m", "pytest", str(HERE / "tests"), "-q", "-p", "no:cacheprovider", "-W", "ignore"]
    else:
        command = [sys.executable, "-c", RUN, str(HERE), str(CHECKS[name])]
    start = time.perf_counter()
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=REPO)
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    return done.returncode == 0, time.perf_counter() - start, "\n".join(lines[-12:])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=["quality", "security", "api"], default=["quality", "security", "api"])
    args = parser.parse_args()

    results = []
    for name in args.only:
        print(f"\n━━ {name} ━━")
        passed, took, tail = run(name)
        print(tail)
        results.append((name, passed, took))

    print("\nRelease checks")
    for name, passed, took in results:
        print(f"  {'✅ pass' if passed else '❌ FAIL'}  {name:<9} {took:5.0f} s")
    failed = [name for name, passed, _ in results if not passed]
    print("\nReady to deploy." if not failed else f"\nDon't deploy: {', '.join(failed)} failed.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
