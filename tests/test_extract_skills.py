# Unit checks for the keyword-based skill extraction in src/extract_skills.py.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from extract_skills import (  # noqa: E402
    build_processed_skills,
    extract_skills_from_text,
    load_job_postings,
    load_skills_taxonomy,
)

TAXONOMY = load_skills_taxonomy()


def test_whole_words_only_java_is_not_javascript():
    assert set(extract_skills_from_text("We use Java and SQL daily.", TAXONOMY)) >= {"Java", "SQL"}
    assert "JavaScript" not in extract_skills_from_text("We use Java and SQL daily.", TAXONOMY)
    found = extract_skills_from_text("Front end in JavaScript (JS).", TAXONOMY)
    assert "JavaScript" in found and "Java" not in found


def test_aliases_and_case_are_matched():
    assert "JavaScript" in extract_skills_from_text("Strong js skills", TAXONOMY)
    assert "Python" in extract_skills_from_text("PYTHON required", TAXONOMY)


def test_no_skills_in_unrelated_text():
    assert extract_skills_from_text("Friendly team, free lunch on Fridays.", TAXONOMY) == []


def test_dataset_loads_clean_and_extraction_covers_it():
    postings = load_job_postings()
    assert len(postings) == 2000
    assert postings["job_id"].is_unique
    long_df = build_processed_skills(postings, TAXONOMY)
    assert set(long_df["job_id"]) <= set(postings["job_id"])
    assert {"job_id", "skill", "category", "role_category", "location", "posted_date"} <= set(long_df.columns)
