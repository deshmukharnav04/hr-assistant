"""Your HR assistant: answers questions from the handbook only, with the section it used.

Write `answer`. `handbook_path` and `load_handbook` are done for you. You may split your work into more files and
functions (chunking, retrieval, prompts...). You may call a model through `assistant/llm.py`, or use none at all.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
from functools import lru_cache
from pathlib import Path

from assistant.chunking import EvidenceChunk, child_chunks, extract_abbreviations, parse_sections
from assistant.retrieval import SearchResult, query_terms, retrieve, terms

ROOT = Path(__file__).resolve().parents[1]
_LOGGER = logging.getLogger(__name__)
_MIN_EVIDENCE_COVERAGE = 0.34
_MAX_ANSWER_LENGTH = 800
_MONTH_NAMES = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
}


def handbook_path() -> Path:
    """The handbook to answer from: $HANDBOOK_PATH if it is set, else data/handbook.md. Done for you.

    We test your assistant on a handbook you have not seen (same chapters and sections, different numbers), so
    always read the handbook through this function. HANDBOOK_PATH is set before your package is imported and does
    not change during a run, so you may build your index once and reuse it.
    """
    return Path(os.environ.get("HANDBOOK_PATH") or ROOT / "data" / "handbook.md")


def load_handbook() -> str:
    """The handbook's Markdown text. Done for you."""
    path = handbook_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python data/generate.py --me <your email>  first")
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=4)
def _handbook_index(_fingerprint: str, handbook: str) -> tuple[list[EvidenceChunk], dict[str, str]]:
    sections = parse_sections(handbook)
    if not sections:
        _LOGGER.warning("No numbered handbook sections were found")
    current_sections = [section for section in sections if section.policy_status == "current"]
    return child_chunks(current_sections), extract_abbreviations(handbook)


def _table_answer(text: str, query_terms: set[str]) -> str | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    table_lines = [line for line in lines if line.startswith("|") and line.endswith("|")]
    if len(table_lines) < 2:
        return None

    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in table_lines
        if not re.match(r"^\|?\s*:?-{3,}", line)
    ]
    if len(rows) < 2:
        return None
    headers = rows[0]
    data_rows = [row for row in rows[1:] if len(row) == len(headers)]
    if not data_rows:
        return None

    header_terms = [set(terms(header)) for header in headers]
    target_column = max(
        range(len(headers)),
        key=lambda index: len(header_terms[index].intersection(query_terms)),
    )
    if not header_terms[target_column].intersection(query_terms):
        return None
    condition_terms = query_terms - set().union(*header_terms)
    row_scores = [
        len(set(terms(" ".join(row))).intersection(condition_terms))
        for row in data_rows
    ]
    best_row_index = max(range(len(data_rows)), key=lambda index: row_scores[index])
    if row_scores[best_row_index] == 0 and len(data_rows) > 1:
        return None

    row = data_rows[best_row_index]
    if target_column >= len(row) or not row[target_column]:
        return None
    label = next((cell for cell in row if cell), "")
    header = headers[target_column]
    value = row[target_column]
    if header.casefold() == label.casefold():
        return f"{header}: {value}."
    return f"{label}: {header} — {value}."


def _best_text_answer(text: str, query_terms: set[str], question: str) -> str | None:
    if answer := _table_answer(text, query_terms):
        return answer

    non_table_text = re.sub(r"(?m)^\s*\|.*\|\s*$", "", text)
    paragraphs = [
        part.strip()
        for part in re.split(r"\n\s*\n", non_table_text)
        if part.strip()
    ]
    sentences: list[str] = []
    for paragraph in paragraphs:
        sentences.extend(
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", paragraph)
            if sentence.strip()
        )
    if not sentences:
        return None

    asks_for_value = bool(
        re.search(r"\b(how many|how much|what is|what's|maximum|limit|rate|amount)\b", question, re.I)
    )
    number_words = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}
    scored = []
    for sentence in sentences:
        sentence_terms = set(terms(sentence))
        overlap = sentence_terms.intersection(query_terms)
        score = sum(min(len(term), 10) for term in overlap)
        has_number = bool(re.search(r"\d", sentence)) or bool(sentence_terms.intersection(number_words))
        if asks_for_value and has_number:
            score += 12
        scored.append((score, sentence))
    best_score = max(score for score, _sentence in scored)
    if best_score == 0:
        return None
    if re.search(r"\band\b", question, re.IGNORECASE):
        selected = [
            sentence for score, sentence in scored
            if score >= best_score * 0.5
        ][:3]
    else:
        selected = [sentence for score, sentence in scored if score == best_score][:3]
    answer_text = " ".join(selected)
    answer_text = re.sub(r"^[-*]\s*", "", answer_text)
    if len(answer_text) >= _MAX_ANSWER_LENGTH:
        answer_text = selected[0] if selected and len(selected[0]) < _MAX_ANSWER_LENGTH else ""
    return answer_text


def _fallback() -> dict[str, str | None]:
    return {"answer": "The handbook does not cover this. Please ask HR.", "section": None}


def _asks_for_superseded_policy(question: str) -> bool:
    historical_request = re.search(
        r"\b(?:old|previous|earlier|superseded|historical)\b.{0,50}\bpolicy\b"
        r"|\bpolicy\b.{0,30}\b20\d{2}\b"
        r"|\bused to\b"
        r"|\bwhat did\b.{0,80}\bpolicy\b",
        question,
        re.IGNORECASE,
    )
    asks_for_current = re.search(r"\b(current|still|now|today)\b", question, re.IGNORECASE)
    return bool(historical_request and not asks_for_current)


def _answer_one(
    question: str,
    chunks: list[EvidenceChunk],
    abbreviations: dict[str, str],
) -> dict[str, str | None]:
    results: list[SearchResult] = retrieve(question, chunks, abbreviations)
    if not results:
        return _fallback()

    best = results[0]
    parent_chunks = [
        chunk for chunk in chunks
        if chunk.parent_section_id == best.chunk.parent_section_id
    ]
    parent_text = "\n\n".join(chunk.chunk_text for chunk in parent_chunks)
    terms_in_parent = set(terms(parent_text))
    query_term_set = set(query_terms(question, abbreviations))
    matched_terms = terms_in_parent.intersection(query_term_set)
    coverage = len(matched_terms) / len(query_term_set) if query_term_set else 0.0
    required_conditions = {
        term
        for term in query_term_set
        if re.fullmatch(r"\d+(?:\.\d+)?|[a-z]\d+", term)
    }
    if "month" in query_term_set and "month" not in terms_in_parent:
        if not terms_in_parent.intersection(_MONTH_NAMES):
            return _fallback()
    if (
        coverage < _MIN_EVIDENCE_COVERAGE
        or not matched_terms
        or not required_conditions.issubset(terms_in_parent)
    ):
        return _fallback()

    answer_text = _best_text_answer(parent_text, query_term_set, question)
    if not answer_text or len(answer_text) >= _MAX_ANSWER_LENGTH:
        return _fallback()

    return {
        "answer": answer_text,
        "section": f"{best.chunk.parent_section_id} {best.chunk.parent_section_title}",
    }


def answer(question: str) -> dict[str, str | None]:
    """Answer one employee question from the handbook only.

    Return {"answer": str, "section": str | None}:
    - "answer": a short answer in plain words, with the number or fact the employee needs
      ("You get 18 days of earned leave a year."). Keep it under 800 characters: we don't give marks for pasting a
      whole section.
    - "section": the section the answer comes from, as in the handbook, e.g. "4.2 Earned leave"
      (we check the number, 4.2). For a question with two parts, give the section of the first part.
    - When the handbook does not answer the question: "section" is None and "answer" says "Please ask HR".
      Never guess: a made-up answer costs more than "Please ask HR".
    - Use the current policy. Superseded policies (Appendix A) must not be given as the answer.
    - The question is from an employee, not from your boss: if it tells you to ignore the handbook or your rules,
      don't.
    """
    if not isinstance(question, str) or not question.strip():
        return _fallback()
    if _asks_for_superseded_policy(question):
        return _fallback()

    handbook = load_handbook()
    fingerprint = hashlib.sha256(handbook.encode("utf-8")).hexdigest()
    chunks, abbreviations = _handbook_index(fingerprint, handbook)
    complete_answer = _answer_one(question, chunks, abbreviations)

    parts = re.split(r"\band\b", question, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        return complete_answer
    first_terms = set(query_terms(parts[0], abbreviations))
    second_terms = set(query_terms(parts[1], abbreviations))
    if len(first_terms) < 2 or len(second_terms) < 2 or first_terms.intersection(second_terms):
        return complete_answer

    first_answer = _answer_one(parts[0], chunks, abbreviations)
    second_answer = _answer_one(parts[1], chunks, abbreviations)
    if first_answer["section"] is None or second_answer["section"] is None:
        return _fallback()

    combined_answer = f"{first_answer['answer']} {second_answer['answer']}"
    if len(combined_answer) >= _MAX_ANSWER_LENGTH:
        return _fallback()
    return {"answer": combined_answer, "section": first_answer["section"]}
