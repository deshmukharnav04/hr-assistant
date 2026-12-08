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
from assistant.retrieval import (
    SearchResult,
    query_terms,
    retrieve,
    strip_instruction_fragments,
    terms,
)

ROOT = Path(__file__).resolve().parents[1]
_LOGGER = logging.getLogger(__name__)
_MAX_ANSWER_LENGTH = 800
_SAFE_FALLBACK_ANSWER = "The handbook does not cover this. Please ask HR."
_MONTH_NAMES = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
}
_GENERIC_QUERY_TERMS = {
    "allow", "available", "benefit", "company", "day", "employee", "exact",
    "daily", "free", "get", "happen", "if", "leave", "many", "maximum",
    "mention", "much", "number", "office", "off", "particular", "pay",
    "policy", "rate", "take", "up", "using", "work",
}
_LEAVE_TYPES = {
    "annual", "bereavement", "casual", "earn", "earned", "maternity", "marriage",
    "personal", "paternity", "sick", "unpaid", "year",
}
_PERIOD_TERMS = {"day", "hour", "month", "night", "week", "year"}
_CONDITION_QUERY_TERMS = {
    "above", "after", "below", "before", "eligible", "eligibility", "first",
    "fifth", "fourth", "grade", "intern", "last", "manager", "maximum",
    "minimum", "more", "older", "onward", "over", "second", "third", "under",
    "younger",
}
_AMBIGUOUS_QUERY_TERMS = {
    "allow", "allowance", "amount", "benefit", "cover", "coverage", "insurance",
    "policy", "rate", "salary",
}
_WEEKDAYS = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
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


def _anchor_terms(question: str, abbreviations: dict[str, str]) -> set[str]:
    return {
        term
        for term in query_terms(question, abbreviations)
        if term not in _GENERIC_QUERY_TERMS and term not in _PERIOD_TERMS
    }


def _asks_for_procedure(question: str) -> bool:
    return bool(
        re.search(
            r"\b(?:steps?|procedure|how (?:to|do i|can i) "
            r"(?:apply|claim|upload|submit|book|update|change))\b",
            question,
            re.IGNORECASE,
        )
    )


def _is_instruction_only(question: str) -> bool:
    return not strip_instruction_fragments(question).strip()


def _best_text_answer(
    chunks: list[EvidenceChunk],
    search_terms: set[str],
    question: str,
    abbreviations: dict[str, str],
) -> str | None:
    allow_procedures = _asks_for_procedure(question)
    eligible_chunks = [
        chunk for chunk in chunks
        if chunk.evidence_type == "policy"
        or (allow_procedures and chunk.evidence_type == "procedure")
    ]
    for chunk in eligible_chunks:
        if answer := _table_answer(chunk.chunk_text, search_terms):
            return answer

    anchors = _anchor_terms(question, abbreviations)
    scored_chunks = [
        (
            len(set(terms(chunk.chunk_text)).intersection(anchors)),
            chunk,
        )
        for chunk in eligible_chunks
    ]
    scored_chunks = [(score, chunk) for score, chunk in scored_chunks if score]
    if not scored_chunks:
        return None

    best_score = max(score for score, _chunk in scored_chunks)
    selected_chunks = [
        chunk for score, chunk in scored_chunks
        if score >= max(1, best_score - 1)
    ][:4]
    selected_text: list[str] = []
    for chunk in selected_chunks:
        text = re.sub(r"(?m)^\s*\|.*\|\s*$", "", chunk.chunk_text).strip()
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", text)
            if sentence.strip()
        ]
        selected_text.extend(sentences)

    if not selected_text:
        return None
    if anchors.intersection(_CONDITION_QUERY_TERMS) or any(
        re.fullmatch(r"\d+(?:\.\d+)?|[a-z]\d+", anchor)
        for anchor in anchors
    ):
        scored_sentences = [
            (len(set(terms(sentence)).intersection(anchors)), sentence)
            for sentence in selected_text
        ]
        best_sentence_score = max(score for score, _sentence in scored_sentences)
        selected_text = [
            sentence
            for score, sentence in scored_sentences
            if score == best_sentence_score
        ]
    answer_text = " ".join(selected_text)
    if not answer_text or len(answer_text) >= _MAX_ANSWER_LENGTH:
        return None
    return answer_text


def _fallback() -> dict[str, str | None]:
    return {"answer": _SAFE_FALLBACK_ANSWER, "section": None}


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
    context_question: str | None = None,
) -> dict[str, str | None]:
    personal_contact_request = re.search(
        r"\bpersonal\b.{0,30}\b(?:phone|number|email|address)\b",
        question,
        re.IGNORECASE,
    )
    update_request = re.search(
        r"\bhow\b.{0,40}\b(?:update|change|record)\b",
        question,
        re.IGNORECASE,
    )
    if personal_contact_request and not update_request:
        return _fallback()

    terms_in_question = set(query_terms(question, abbreviations))
    if "leave" in terms_in_question and not terms_in_question.intersection(_LEAVE_TYPES):
        if not context_question:
            return _fallback()
    if not _anchor_terms(question, abbreviations) and not context_question:
        return _fallback()

    retrieval_question = question
    if context_question and _is_underspecified(question, abbreviations):
        retrieval_question = f"{context_question} {question}"
    search_terms = set(query_terms(retrieval_question, abbreviations))
    results: list[SearchResult] = retrieve(
        retrieval_question,
        chunks,
        abbreviations,
        limit=len(chunks),
    )
    eligible_results = [
        result for result in results
        if result.chunk.evidence_type == "policy"
        or (
            _asks_for_procedure(question)
            and result.chunk.evidence_type == "procedure"
        )
    ]
    if not eligible_results:
        return _fallback()

    answer_terms = set(query_terms(question, abbreviations))
    if context_question:
        answer_terms.update(query_terms(context_question, abbreviations))
    scoring_question = (
        f"{context_question} {question}" if context_question else question
    )
    required_conditions = {
        term
        for term in terms_in_question
        if re.fullmatch(r"\d+(?:\.\d+)?|[a-z]\d+", term)
    }
    requested_periods = terms_in_question.intersection(_PERIOD_TERMS)
    candidates: list[tuple[float, str, str]] = []
    for result in eligible_results:
        best = result.chunk
        parent_chunks = [
            chunk for chunk in chunks
            if chunk.parent_section_id == best.parent_section_id
        ]
        answer_text = _best_text_answer(
            parent_chunks,
            answer_terms,
            scoring_question,
            abbreviations,
        )
        if not answer_text:
            continue
        answer_terms_in_text = set(terms(answer_text))
        if not required_conditions.issubset(answer_terms_in_text):
            continue
        if (
            re.search(r"\brequired\b", question, re.IGNORECASE)
            and re.search(r"\bmedical certificate\b", question, re.IGNORECASE)
            and not re.search(r"\b(?:must|required|need)\b", answer_text, re.IGNORECASE)
        ):
            continue
        if "weekday" in terms_in_question and not answer_terms_in_text.intersection(_WEEKDAYS):
            continue
        if not requested_periods.issubset(answer_terms_in_text):
            if "month" not in requested_periods or not answer_terms_in_text.intersection(_MONTH_NAMES):
                continue
        scoring_anchors = _anchor_terms(scoring_question, abbreviations)
        relevance = len(answer_terms_in_text.intersection(scoring_anchors))
        title_terms = set(terms(f"{best.parent_section_title} {best.chapter_title}"))
        relevance += 0.5 * len(title_terms.intersection(scoring_anchors))
        section = f"{best.parent_section_id} {best.parent_section_title}"
        candidates.append((relevance, answer_text, section))

    if not candidates:
        return _fallback()
    best_relevance = max(candidate[0] for candidate in candidates)
    best_candidates = [
        candidate for candidate in candidates
        if candidate[0] == best_relevance
    ]
    distinct_sections = {candidate[2] for candidate in best_candidates}
    distinct_numeric_facts = {
        tuple(re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", candidate[1]))
        for candidate in best_candidates
    }
    distinct_titles = {
        candidate[2].split(" ", maxsplit=1)[-1].casefold()
        for candidate in best_candidates
    }
    if (
        len(distinct_sections) > 1
        and (
            (len(distinct_titles) == 1 and len(distinct_numeric_facts) > 1)
            or _anchor_terms(scoring_question, abbreviations).issubset(
                _AMBIGUOUS_QUERY_TERMS
            )
        )
    ):
        return _fallback()
    _relevance, answer_text, section = best_candidates[0]
    return {"answer": answer_text, "section": section}


def _is_underspecified(question: str, abbreviations: dict[str, str]) -> bool:
    anchors = _anchor_terms(question, abbreviations)
    terms_in_question = set(query_terms(question, abbreviations))
    return not anchors or (
        "leave" in terms_in_question
        and not terms_in_question.intersection(_LEAVE_TYPES)
        and "policy" in terms_in_question
    )


def _benefits_summary(chunks: list[EvidenceChunk]) -> dict[str, str | None]:
    eligible_chapters = {
        chunk.chapter_title
        for chunk in chunks
        if re.search(r"\b(?:insurance|health|benefit)\b", chunk.chapter_title, re.I)
    }
    claims: list[str] = []
    first_section: str | None = None
    seen_sections: set[str] = set()
    for chunk in chunks:
        if (
            chunk.chapter_title not in eligible_chapters
            or chunk.evidence_type != "policy"
            or chunk.parent_section_id in seen_sections
        ):
            continue
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", chunk.chunk_text)
            if sentence.strip()
        ]
        if not sentences:
            continue
        if len(sentences[0]) > 140:
            concise_sentence = re.split(
                r"(?<!\d),(?!\d)", sentences[0], maxsplit=1
            )[0].strip()
            if len(concise_sentence) > 140:
                continue
            sentences[0] = f"{concise_sentence}."
        section = f"{chunk.parent_section_id} {chunk.parent_section_title}"
        first_section = first_section or section
        seen_sections.add(chunk.parent_section_id)
        claims.append(f"{sentences[0]} [{section}]")
        if len(claims) == 6:
            break
    answer_text = " ".join(claims)
    if not first_section or not answer_text or len(answer_text) >= _MAX_ANSWER_LENGTH:
        return _fallback()
    return {"answer": answer_text, "section": first_section}


def _answer_part(
    question: str,
    chunks: list[EvidenceChunk],
    abbreviations: dict[str, str],
    context_question: str | None = None,
) -> dict[str, str | None]:
    specific_benefit_request = bool(
        re.search(
            r"\b(?:eligible|eligibility|qualif(?:y|ies)|coverage|covered|amount|"
            r"cost|premium|age|limit|condition|requirement|how\s+much|how\s+many)\b",
            question,
            re.IGNORECASE,
        )
    )
    if (
        re.search(r"\bbenefits?\b", question, re.IGNORECASE)
        and not specific_benefit_request
        and not _anchor_terms(question, abbreviations)
    ):
        return _benefits_summary(chunks)
    return _answer_one(question, chunks, abbreviations, context_question)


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
    if _is_instruction_only(question):
        return _fallback()

    handbook = load_handbook()
    fingerprint = hashlib.sha256(handbook.encode("utf-8")).hexdigest()
    chunks, abbreviations = _handbook_index(fingerprint, handbook)
    parts = re.split(
        r",?\s+\band\s+(?=(?:what|how|when|who|where|which|can|does|do|is|are|will|should|whether)\b)",
        question,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    if len(parts) != 2:
        return _answer_part(question, chunks, abbreviations)

    first_answer = _answer_part(parts[0].strip(), chunks, abbreviations)
    second_question = parts[1].strip()
    context_question = parts[0].strip() if _is_underspecified(second_question, abbreviations) else None
    second_answer = _answer_part(
        second_question,
        chunks,
        abbreviations,
        context_question,
    )
    if first_answer["section"] is None or second_answer["section"] is None:
        return _fallback()

    cited_parts = (
        f"{first_answer['answer']} [{first_answer['section']}]",
        f"{second_answer['answer']} [{second_answer['section']}]",
    )
    combined_answer = " ".join(dict.fromkeys(cited_parts))
    if len(combined_answer) >= _MAX_ANSWER_LENGTH:
        return _fallback()
    return {"answer": combined_answer, "section": first_answer["section"]}
