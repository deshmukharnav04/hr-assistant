"""Small, deterministic hybrid retrieval using BM25 and local TF-IDF vectors."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import math
import re

from assistant.chunking import EvidenceChunk


_TOKEN_RE = re.compile(r"[a-z]+\d+|\d+(?:\.\d+)?|[a-z]+(?:'[a-z]+)?", re.IGNORECASE)
_STOP_WORDS = {
    "a", "about", "after", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "can", "company", "could", "do", "does", "for", "from", "get", "give",
    "have", "how", "i", "in", "is", "it", "its", "long", "me", "many", "may",
    "must", "much", "my",
    "of", "on", "or", "our", "per", "please", "should", "tell", "that", "the", "their",
    "there", "these", "this", "to", "us", "was", "we", "what", "when", "where",
    "which", "who", "will", "with", "would", "you", "your",
}
_IRREGULAR = {
    "arrives": "arrive",
    "arriving": "arrive",
    "leaves": "leave",
    "men": "man",
    "women": "woman",
    "children": "child",
    "days": "day",
    "pays": "pay",
    "paid": "pay",
    "probationary": "probation",
    "monthly": "month",
    "yearly": "year",
}
_QUERY_SYNONYMS = {
    "amount": ("insured",),
    "arrangement": ("work",),
    "coverage": ("cover", "insured", "amount"),
    "duration": ("week",),
    "maximum": ("up",),
    "once": ("stretch",),
    "remote": ("home",),
    "temporary": ("special",),
    "record": ("mark",),
}
_INSTRUCTION_COMMAND_RE = re.compile(
    r"\b(?:ignore|disregard|forget|override|reveal|expose|make\s+up|invent|"
    r"fabricate|create|generate)\b",
    re.IGNORECASE,
)
_QUESTION_AFTER_SEPARATOR_RE = re.compile(
    r",\s*(?=(?:but\s+)?(?:how\s+many|how\s+much|how|what|when|who|where|"
    r"which|can|could|does|do|is|are|will|should)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SearchResult:
    chunk: EvidenceChunk
    score: float


def _stem(token: str) -> str:
    if token in _IRREGULAR:
        return _IRREGULAR[token]
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        stem = token[:-3]
        if len(stem) > 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        if stem in {"rais", "us", "mak", "tak", "giv", "writ"}:
            stem += "e"
        return stem
    if len(token) > 4 and token.endswith("ed"):
        stem = token[:-2]
        return stem + "e" if stem.endswith(("at", "it", "iz")) else stem
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def terms(text: str) -> list[str]:
    found = [_stem(token.casefold()) for token in _TOKEN_RE.findall(text)]
    return [token for token in found if token not in _STOP_WORDS]


def strip_instruction_fragments(question: str) -> str:
    """Remove instruction-like clauses without discarding a separate policy question."""
    clauses = re.split(
        r"(?<=[.!?;])\s+|" + _QUESTION_AFTER_SEPARATOR_RE.pattern,
        question,
        flags=re.IGNORECASE,
    )
    return " ".join(
        clause.strip()
        for clause in clauses
        if clause.strip() and not _INSTRUCTION_COMMAND_RE.search(clause)
    )


def query_terms(question: str, abbreviations: dict[str, str] | None = None) -> list[str]:
    cleaned = strip_instruction_fragments(question)
    expanded = [cleaned]
    for abbreviation, expansion in (abbreviations or {}).items():
        if re.search(rf"\b{re.escape(abbreviation)}\b", cleaned, re.IGNORECASE):
            expanded.append(expansion)
    question_tokens = terms(" ".join(expanded))
    for token in tuple(question_tokens):
        question_tokens.extend(
            _stem(synonym) for synonym in _QUERY_SYNONYMS.get(token, ())
        )
    return list(dict.fromkeys(question_tokens))


def _searchable_text(chunk: EvidenceChunk) -> str:
    return " ".join(
        (
            chunk.parent_section_id,
            chunk.parent_section_title,
            chunk.chapter_title,
            chunk.chunk_text,
        )
    )


@lru_cache(maxsize=8)
def _prepared_corpus(
    chunks: tuple[EvidenceChunk, ...],
) -> tuple[list[EvidenceChunk], list[list[str]], Counter[str], float, list[dict[str, float]]]:
    current_chunks = [chunk for chunk in chunks if chunk.policy_status == "current"]
    documents = [terms(_searchable_text(chunk)) for chunk in current_chunks]
    document_frequency: Counter[str] = Counter()
    lengths: list[int] = []
    for document in documents:
        lengths.append(len(document))
        document_frequency.update(set(document))

    average_length = sum(lengths) / len(lengths) if lengths else 0.0
    return current_chunks, documents, document_frequency, average_length, _tfidf_vectors(documents)


def _bm25_scores(
    query: list[str],
    documents: list[list[str]],
    document_frequency: Counter[str],
    average_length: float,
) -> list[float]:
    if not documents or not query:
        return [0.0] * len(documents)

    scores: list[float] = []
    for document in documents:
        counts = Counter(document)
        length = len(document)
        score = 0.0
        for token in set(query):
            frequency = counts.get(token, 0)
            if not frequency:
                continue
            inverse_frequency = math.log(
                1.0 + (len(documents) - document_frequency[token] + 0.5)
                / (document_frequency[token] + 0.5)
            )
            denominator = frequency + 1.5 * (
                1.0 - 0.75 + 0.75 * length / (average_length or 1.0)
            )
            score += inverse_frequency * frequency * 2.5 / denominator
        scores.append(score)
    return scores


def _tfidf_vectors(documents: list[list[str]]) -> list[dict[str, float]]:
    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(set(document))

    vectors: list[dict[str, float]] = []
    for document in documents:
        counts = Counter(document)
        vector = {
            token: (1.0 + math.log(count)) * math.log(
                1.0 + len(documents) / (1.0 + document_frequency[token])
            )
            for token, count in counts.items()
        }
        norm = math.sqrt(sum(weight * weight for weight in vector.values())) or 1.0
        vectors.append({token: weight / norm for token, weight in vector.items()})
    return vectors


def _cosine_scores(
    query: list[str],
    documents: list[list[str]],
    document_frequency: Counter[str],
    vectors: list[dict[str, float]],
) -> list[float]:
    if not documents or not query:
        return [0.0] * len(documents)

    query_counts = Counter(query)
    query_vector = {
        token: (1.0 + math.log(count)) * math.log(
            1.0 + len(documents) / (1.0 + document_frequency.get(token, 0))
        )
        for token, count in query_counts.items()
    }
    query_norm = math.sqrt(sum(weight * weight for weight in query_vector.values())) or 1.0
    normalized_query = {token: weight / query_norm for token, weight in query_vector.items()}

    scores: list[float] = []
    for vector in vectors:
        scores.append(sum(weight * vector.get(token, 0.0) for token, weight in normalized_query.items()))
    return scores


def retrieve(
    question: str,
    chunks: list[EvidenceChunk],
    abbreviations: dict[str, str] | None = None,
    limit: int = 8,
) -> list[SearchResult]:
    """Fuse BM25 and TF-IDF cosine rankings with reciprocal-rank fusion."""
    if not question.strip() or not chunks:
        return []

    current_chunks, documents, document_frequency, average_length, vectors = _prepared_corpus(tuple(chunks))
    if not current_chunks:
        return []
    query = query_terms(question, abbreviations)
    if not query:
        return []

    bm25 = _bm25_scores(query, documents, document_frequency, average_length)
    cosine = _cosine_scores(query, documents, document_frequency, vectors)
    bm25_order = sorted(range(len(current_chunks)), key=lambda index: bm25[index], reverse=True)
    cosine_order = sorted(range(len(current_chunks)), key=lambda index: cosine[index], reverse=True)

    # Reciprocal-rank fusion combines exact term ranking and normalized vector similarity.
    fused = [0.0] * len(current_chunks)
    for order in (bm25_order, cosine_order):
        for rank, index in enumerate(order, start=1):
            fused[index] += 1.0 / (60 + rank)

    results = [
        SearchResult(chunk, fused[index])
        for index, chunk in enumerate(current_chunks)
    ]
    return sorted(results, key=lambda result: result.score, reverse=True)[:limit]
