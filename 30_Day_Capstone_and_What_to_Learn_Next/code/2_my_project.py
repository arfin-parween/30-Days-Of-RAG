"""Day 30, script 2: Ask My Docs on your own documents, the capstone.

    init     a new project folder: project.json, docs/, an empty eval.jsonl
    check    load, scan, index, evaluate; writes REPORT.md into the project folder
    search   the top sections for a question (no LLM)
    ask      an answer with citations from your LLM
    draft    your LLM drafts eval questions; you check them before using them
    serve    the Day 29 API, on your documents

Run from the repo root:
    python 30_Day_Capstone_and_What_to_Learn_Next/code/2_my_project.py check 30_Day_Capstone_and_What_to_Learn_Next/example_project
    python 30_Day_Capstone_and_What_to_Learn_Next/code/2_my_project.py init my_project
    python 30_Day_Capstone_and_What_to_Learn_Next/code/2_my_project.py search my_project "How do I ...?"
    python 30_Day_Capstone_and_What_to_Learn_Next/code/2_my_project.py ask my_project "How do I ...?"
    python 30_Day_Capstone_and_What_to_Learn_Next/code/2_my_project.py draft my_project --n 10
    python 30_Day_Capstone_and_What_to_Learn_Next/code/2_my_project.py serve my_project
"""

import argparse
import json
import os
import sys
from pathlib import Path

from ask_my_docs import config
from ask_my_docs.metadata import CURRENT_ONLY
from ask_my_docs.project import Project, draft_questions, init

HERE = Path(__file__).resolve().parent


def loaded(folder: Path, as_written: bool = False):
    project = Project.open(folder)
    if as_written:
        project = project.as_written()
    documents, findings = project.load()
    return project, documents, findings, project.index(documents)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "check", "search", "ask", "draft", "serve"):
        command = sub.add_parser(name)
        command.add_argument("folder", type=Path, help="the project folder")
        if name in ("search", "ask"):
            command.add_argument("question")
        if name == "draft":
            command.add_argument("--n", type=int, default=10, help="how many sections to draft from")
        if name == "check":
            command.add_argument("--k", type=int, default=config.TOP_K)
            command.add_argument("--as-written", action="store_true",
                                 help="ignore trusted and skip_sections, to measure what they do")
        if name == "serve":
            command.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.command == "init":
        path = init(args.folder)
        print(f"created {path.as_posix()}")
        print(f"next: put your documents in {(args.folder / 'docs').as_posix()}/, then run `check`")
        return

    if args.command == "serve":
        import uvicorn
        os.environ["ASK_MY_DOCS_PROJECT"] = str(args.folder.resolve())
        sys.path.insert(0, str(HERE))
        uvicorn.run("ask_my_docs.api:create_app", factory=True, host=os.getenv("HOST", "127.0.0.1"), port=args.port)
        return

    project, documents, findings, index = loaded(args.folder, getattr(args, "as_written", False))

    if args.command == "check":
        report = project.evaluate(index, documents, findings, k=args.k)
        print(f"\n📁 {project.name}")
        for line in report.lines():
            print(f"   {line}")
        out = args.folder / ("REPORT_as_written.md" if args.as_written else "REPORT.md")
        out.write_text(report.markdown(), encoding="utf-8", newline="\n")
        print(f"\n   wrote {out.as_posix()}")

    elif args.command == "search":
        for n, (chunk, score) in enumerate(index.search(args.question, where=CURRENT_ONLY), start=1):
            print(f"[{n}] {score:.3f}  {chunk.label()}")

    elif args.command == "ask":
        from ask_my_docs.pipeline import answer
        from ask_my_docs.security import check_output
        result = answer(args.question, index, where=CURRENT_ONLY)
        guard = check_output(result.text, result.context) if not result.refused_early else None
        print(guard.safe_text if guard else result.text)
        for n, (chunk, _) in enumerate(result.hits, start=1):
            print(f"   [{n}] {chunk.label()}")
        if guard and guard.problems:
            print("   🛡️ removed: " + "; ".join(guard.problems))

    elif args.command == "draft":
        drafts, dropped = draft_questions(documents, args.n)
        out = args.folder / "eval_drafts.jsonl"
        out.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in drafts), encoding="utf-8", newline="\n")
        print(f"{len(drafts)} drafts in {out.as_posix()}, {len(dropped)} dropped:")
        for reason in dropped:
            print(f"   ✗ {reason}")
        print("Read every draft. Fix or delete it, then move the good ones into your eval file.")


if __name__ == "__main__":
    main()
