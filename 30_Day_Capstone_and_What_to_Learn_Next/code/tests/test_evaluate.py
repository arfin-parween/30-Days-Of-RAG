"""Offline synthetic tests for alternate eval sources (Day 30).

Run from the repo root:
    python -m pytest 30_Day_Capstone_and_What_to_Learn_Next/code/tests -q
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the day's code folder, for ask_my_docs

from ask_my_docs.chunkers import Chunk  # noqa: E402
from ask_my_docs.evaluate import is_hit, load_eval_set  # noqa: E402
from ask_my_docs.loaders import Document  # noqa: E402


def write_eval(tmp_path: Path, *items: dict) -> Path:
    path = tmp_path / "eval.jsonl"
    path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    return path


def documents() -> list[Document]:
    return [
        Document("Alpha mentions the first fact.", {"source": "alpha.md"}),
        Document("Beta has the second FACT.", {"source": "beta.md"}),
        Document("Gamma has the second fact too.", {"source": "nested/gamma.md"}),
    ]


def test_scalar_source_and_errors_are_unchanged(tmp_path):
    path = write_eval(tmp_path, {"question": "q", "source": "alpha.md", "evidence": "the first fact"})
    items = load_eval_set(documents(), path)
    assert items[0]["source"] == "alpha.md"
    assert is_hit(Chunk("alpha.md", "", "It mentions THE FIRST FACT here."), items[0])
    assert not is_hit(Chunk("beta.md", "", "the first fact"), items[0])
    assert not is_hit(Chunk("a.md", "", "the first fact"), items[0])
    assert not is_hit(Chunk("alpha.md", "", "unrelated text"), items[0])

    missing_source = write_eval(tmp_path, {"question": "q", "source": "missing.md", "evidence": "x"})
    with pytest.raises(SystemExit) as error:
        load_eval_set(documents(), missing_source)
    assert str(error.value) == "eval.jsonl item 1: source 'missing.md' is not loaded"

    missing_evidence = write_eval(tmp_path, {"question": "q", "source": "alpha.md", "evidence": "not there"})
    with pytest.raises(SystemExit) as error:
        load_eval_set(documents(), missing_evidence)
    assert str(error.value) == "eval.jsonl item 1: evidence 'not there' is not in alpha.md"


def test_list_source_accepts_evidence_in_any_accepted_document(tmp_path):
    path = write_eval(
        tmp_path,
        {"question": "q", "source": ["alpha.md", "beta.md"], "evidence": "second fact"},
    )
    item = load_eval_set(documents(), path)[0]
    assert item["source"] == ["alpha.md", "beta.md"]
    assert is_hit(Chunk("beta.md", "", "It has the SECOND FACT."), item)
    assert is_hit(Chunk("alpha.md", "", "the second fact is here"), item)
    assert not is_hit(Chunk("beta.md", "", "unrelated text"), item)
    assert not is_hit(Chunk("nested/gamma.md", "", "the second fact"), item)


def test_list_source_requires_exact_file_names(tmp_path):
    path = write_eval(
        tmp_path,
        {"question": "q", "source": ["nested/gamma.md"], "evidence": "second fact"},
    )
    item = load_eval_set(documents(), path)[0]
    assert is_hit(Chunk("nested/gamma.md", "", "the second fact"), item)
    assert not is_hit(Chunk("gamma.md", "", "the second fact"), item)
    assert not is_hit(Chunk("nested/gamma.md.bak", "", "the second fact"), item)
    assert not is_hit(Chunk("other/nested/gamma.md", "", "the second fact"), item)


@pytest.mark.parametrize(
    "source",
    [[], ["alpha.md", "missing.md"], ["alpha.md", 3]],
)
def test_bad_source_lists_are_rejected(tmp_path, source):
    path = write_eval(tmp_path, {"question": "q", "source": source, "evidence": "the first fact"})
    with pytest.raises(SystemExit):
        load_eval_set(documents(), path)


def test_list_source_rejects_evidence_in_no_accepted_document(tmp_path):
    path = write_eval(
        tmp_path,
        {"question": "q", "source": ["alpha.md", "beta.md"], "evidence": "second fact"},
    )
    with pytest.raises(SystemExit) as error:
        load_eval_set(
            [Document("Alpha only.", {"source": "alpha.md"}), Document("Beta only.", {"source": "beta.md"})],
            path,
        )
    assert "evidence" in str(error.value)
    assert "second fact" in str(error.value)
