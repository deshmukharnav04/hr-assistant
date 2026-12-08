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


def numeric_unit_facts(text):
    number_pattern = re.compile(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?")
    unit_pattern = re.compile(
        r"\b(?:per\s+(?:night|km|month|year)|days?|weeks?|months?|years?|"
        r"hours?|minutes?|km|gb|sessions?|times?)\b",
        re.IGNORECASE,
    )
    facts = set()
    for number in number_pattern.finditer(text):
        context_start = max(0, number.start() - 32)
        context_end = min(len(text), number.end() + 32)
        units = [
            unit for unit in unit_pattern.finditer(text, context_start, context_end)
            if unit.end() <= number.start() or unit.start() >= number.end()
        ]
        if not units:
            continue
        closest_unit = min(
            units,
            key=lambda unit: min(
                abs(number.start() - unit.end()),
                abs(unit.start() - number.end()),
            ),
        )
        unit = closest_unit.group().casefold()
        if not unit.startswith("per "):
            unit = unit.rstrip("s")
        facts.add((number.group().replace(",", ""), unit))
    return facts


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
    expected_numeric_facts = numeric_unit_facts(case["expected_answer"])
    actual_numeric_facts = numeric_unit_facts(result["answer"])
    assert expected_numeric_facts.issubset(actual_numeric_facts)
    for citation in case.get("must_cite", []):
        assert normalize(citation) in normalize(result["answer"])
    for forbidden in case.get("must_not_include", []):
        assert normalize(forbidden) not in normalize(result["answer"])
