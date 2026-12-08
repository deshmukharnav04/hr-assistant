from assistant.chunking import child_chunks, extract_abbreviations, parse_sections


def test_parses_sections_without_relying_on_fixed_numbers_or_titles():
    handbook = """## Contents
- 2.7 Flexible work

## 2. Working patterns
Introductory text.

### 2.7 Flexible work
Current policy text.

## Appendix A: Superseded policies
### A.1 Flexible work (superseded)
Old policy text.
"""

    sections = parse_sections(handbook)

    assert [(section.section_id, section.title, section.policy_status) for section in sections] == [
        ("2.7", "Flexible work", "current"),
        ("A.1", "Flexible work (superseded)", "superseded"),
    ]


def test_child_chunks_keep_markdown_tables_together_and_parent_metadata():
    table = "\n".join(
        [
            "| Grade | Limit |",
            "|---|---|",
            "| G1 | 100 |",
            "| G2 | 200 |",
        ]
    )
    section = parse_sections(f"## 1. Chapter\n### 1.1 Policy\n{table}")[0]

    chunks = child_chunks([section], max_words=2)

    assert len(chunks) == 1
    assert chunks[0].chunk_text == table
    assert chunks[0].parent_section_id == "1.1"
    assert chunks[0].parent_section_title == "Policy"


def test_reads_glossary_abbreviations_dynamically():
    glossary = "### B.1 Abbreviations\n- WFH: work from home (5.1).\n- EL: earned leave (4.2)."

    assert extract_abbreviations(glossary) == {
        "WFH": "work from home",
        "EL": "earned leave",
    }


def test_classifies_policy_examples_and_procedures_separately():
    section = parse_sections(
        """## 2 Attendance
### 2.3 Late arrival
Arriving after the grace period counts as a late mark.

Example: Ravi arrives late three times.

How to record attendance:

1. Open the HR portal.
"""
    )[0]

    assert [chunk.evidence_type for chunk in child_chunks([section])] == [
        "policy",
        "example",
        "procedure",
        "procedure",
    ]
