"""Parse handbook Markdown into policy sections and child evidence chunks."""
from __future__ import annotations

from dataclasses import dataclass
import re


_HEADING_RE = re.compile(r"^(?P<marks>#{1,6})\s+(?P<title>.+?)\s*#*\s*$")
_SECTION_RE = re.compile(r"^(?P<section_id>\d+\.\d+|[A-Z]\.\d+)\s+(?P<title>.+?)\s*$")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_ABBREVIATION_RE = re.compile(
    r"^\s*[-*]\s*([A-Z][A-Z0-9]{1,})\s*:\s*(.+?)\s*\((\d+\.\d+)\)\.?\s*$",
    re.MULTILINE,
)


@dataclass(frozen=True)
class PolicySection:
    section_id: str
    title: str
    chapter_title: str
    body: str
    policy_status: str

@dataclass(frozen=True)
class EvidenceChunk:
    parent_section_id: str
    parent_section_title: str
    chapter_title: str
    chunk_id: str
    chunk_text: str
    policy_status: str
    child_index: int
    evidence_type: str


def parse_sections(markdown: str) -> list[PolicySection]:
    """Extract numbered Markdown sections while retaining their full bodies."""
    sections: list[PolicySection] = []
    chapter_title = ""
    section: tuple[str, str, str, list[str], str] | None = None

    def save_current() -> None:
        if section is None:
            return
        section_id, title, chapter, body_lines, status = section
        body = "\n".join(body_lines).strip()
        sections.append(PolicySection(section_id, title, chapter, body, status))

    for line in markdown.splitlines():
        heading = _HEADING_RE.match(line)
        if heading:
            level = len(heading.group("marks"))
            heading_title = heading.group("title").strip()
            if level <= 2:
                save_current()
                section = None
                chapter_title = heading_title
                continue
            if level >= 3:
                save_current()
                section = None
                section_match = _SECTION_RE.match(heading_title)
                if section_match:
                    section_id = section_match.group("section_id")
                    title = section_match.group("title").strip()
                    superseded = (
                        section_id.upper().startswith("A.")
                        or chapter_title.casefold().startswith("appendix a")
                        or "superseded" in heading_title.casefold()
                        or "obsolete" in heading_title.casefold()
                        or re.search(r"\b(superseded|obsolete)\b", chapter_title, re.I) is not None
                    )
                    section = (
                        section_id,
                        title,
                        chapter_title,
                        [],
                        "superseded" if superseded else "current",
                    )
                continue
        if section is not None:
            section[3].append(line)

    save_current()
    return sections


def _is_table_block(block: str) -> bool:
    return sum(bool(_TABLE_ROW_RE.match(line)) for line in block.splitlines()) >= 2


def _split_long_paragraph(block: str, max_words: int) -> list[str]:
    words = block.split()
    if len(words) <= max_words or _is_table_block(block):
        return [block]

    sentences = re.split(r"(?<=[.!?])\s+", block)
    if len(sentences) == 1:
        return [" ".join(words[start:start + max_words]) for start in range(0, len(words), max_words)]

    pieces: list[str] = []
    current: list[str] = []
    current_words = 0
    for sentence in sentences:
        sentence_words = len(sentence.split())
        if current and current_words + sentence_words > max_words:
            pieces.append(" ".join(current))
            current = []
            current_words = 0
        current.append(sentence)
        current_words += sentence_words
    if current:
        pieces.append(" ".join(current))
    return pieces


def child_chunks(
    sections: list[PolicySection],
    max_words: int = 150,
) -> list[EvidenceChunk]:
    """Split sections at paragraph boundaries, keeping each table intact."""
    chunks: list[EvidenceChunk] = []
    for section in sections:
        blocks = [
            block.strip()
            for block in re.split(r"\n\s*\n", section.body)
            if block.strip()
        ]
        pieces: list[str] = []
        for block in blocks:
            pieces.extend(_split_long_paragraph(block, max_words))

        for child_index, text in enumerate(pieces):
            if re.search(r"\b(?:abbreviations|glossary)\b", section.title, re.IGNORECASE):
                evidence_type = "reference"
            elif re.search(r"\bExample\s*:", text, re.IGNORECASE):
                evidence_type = "example"
            elif re.match(r"^(?:How to\b|\d+\.\s+)", text, re.IGNORECASE):
                evidence_type = "procedure"
            else:
                evidence_type = "policy"
            chunks.append(
                EvidenceChunk(
                    parent_section_id=section.section_id,
                    parent_section_title=section.title,
                    chapter_title=section.chapter_title,
                    chunk_id=f"{section.section_id}:{child_index}",
                    chunk_text=text,
                    policy_status=section.policy_status,
                    child_index=child_index,
                    evidence_type=evidence_type,
                )
            )
    return chunks


def extract_abbreviations(markdown: str) -> dict[str, str]:
    """Read abbreviation expansions from the handbook glossary."""
    return {
        abbreviation: expansion
        for abbreviation, expansion, _section_id in _ABBREVIATION_RE.findall(markdown)
    }
