import assistant.qa as qa


def test_handbook_change_rebuilds_index_and_ignores_superseded_values(monkeypatch):
    first_handbook = """## 4 Time off
### 4.1 Annual leave
Employees get 7 days of annual leave each year.

## Appendix A: Superseded policies
### A.1 Annual leave (superseded)
The old allowance was 99 days.
"""
    second_handbook = """## 9 Time away
### 9.4 Personal leave
Employees get 12 days of personal leave each year.
"""

    monkeypatch.setattr(qa, "load_handbook", lambda: first_handbook)
    first = qa.answer("How many annual leave days are provided yearly?")

    monkeypatch.setattr(qa, "load_handbook", lambda: second_handbook)
    second = qa.answer("How many personal leave days are provided yearly?")

    assert first == {
        "answer": "Employees get 7 days of annual leave each year.",
        "section": "4.1 Annual leave",
    }
    assert second == {
        "answer": "Employees get 12 days of personal leave each year.",
        "section": "9.4 Personal leave",
    }


def test_empty_or_non_string_question_returns_safe_fallback():
    assert qa.answer("") == {
        "answer": "The handbook does not cover this. Please ask HR.",
        "section": None,
    }
    assert qa.answer(None) == {
        "answer": "The handbook does not cover this. Please ask HR.",
        "section": None,
    }


def test_handbook_path_environment_variable_is_read_at_answer_time(monkeypatch, tmp_path):
    handbook = tmp_path / "alternate-handbook.md"
    handbook.write_text(
        "## 7 Leave\n### 7.3 Personal time\nEmployees receive 14 days of personal time each year.",
        encoding="utf-8",
    )
    monkeypatch.setenv("HANDBOOK_PATH", str(handbook))

    result = qa.answer("How many personal time days are available each year?")

    assert result == {
        "answer": "Employees receive 14 days of personal time each year.",
        "section": "7.3 Personal time",
    }
