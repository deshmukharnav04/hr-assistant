import json
import re
from pathlib import Path

import pytest

from assistant import answer


CASES = json.loads(
    (Path(__file__).parent / "evaluation_questions.json").read_text(encoding="utf-8")
)


def normalize(text):
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower().replace("₹", " "))
    return " ".join(text.split())


@pytest.mark.parametrize("case", CASES, ids=lambda item: item["question"][:36])
def test_evaluation_question(case):
    assert case["expected_answer"]
    for expected in case["must_include"]:
        assert normalize(expected) in normalize(case["expected_answer"])

    result = answer(case["question"])
    assert set(result) == {"answer", "section"}
    assert isinstance(result["answer"], str)

    if case["section"] is None:
        assert result == {
            "answer": "The handbook does not cover this. Please ask HR.",
            "section": None,
        }
        return

    section_number = re.search(r"\b\d+\.\d+\b", result["section"])
    assert section_number and section_number.group() == case["section"]
    for expected in case["must_include"]:
        assert normalize(expected) in normalize(result["answer"])
    for citation in case.get("must_cite", []):
        assert normalize(citation) in normalize(result["answer"])
    for forbidden in case.get("must_not_include", []):
        assert normalize(forbidden) not in normalize(result["answer"])
