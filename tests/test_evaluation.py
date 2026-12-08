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

    if case["section"] is None:
        assert result["section"] is None
        assert "ask hr" in normalize(result["answer"])
        return

    section_number = re.search(r"\b\d+\.\d+\b", result["section"])
    assert section_number and section_number.group() == case["section"]
    for expected in case["must_include"]:
        assert normalize(expected) in normalize(result["answer"])
