import json
from pathlib import Path

from raw_gemma.benchmark import (
    BenchmarkExample,
    complete_ranking,
    load_leave_one_out_examples,
    parse_candidate_ids,
    sample_candidates,
)


def test_leave_one_out_test_history_includes_validation(tmp_path: Path):
    split = tmp_path / "splits" / "Beauty"
    split.mkdir(parents=True)
    (split / "train.txt").write_text("u1 a b\n", encoding="utf-8")
    (split / "valid.txt").write_text("u1 c\n", encoding="utf-8")
    (split / "test.txt").write_text("u1 d\n", encoding="utf-8")
    examples = load_leave_one_out_examples(tmp_path, "Beauty", "test")
    assert examples == [BenchmarkExample("Beauty", "u1", ("a", "b", "c"), "d")]


def test_candidate_sampling_is_deterministic_and_excludes_history():
    example = BenchmarkExample("Beauty", "u1", ("a", "b"), "target")
    catalog = ["a", "b", "target", "n1", "n2", "n3", "n4"]
    first = sample_candidates(example, catalog, 4, seed=42)
    second = sample_candidates(example, catalog, 4, seed=42)
    assert first == second
    assert first[0] == "target"
    assert len(set(first)) == 4
    assert not set(first[1:]) & {"a", "b", "target"}


def test_parse_and_complete_generated_candidate_ids():
    text = "C03, C1, explanation C03, C99, C00"
    parsed = parse_candidate_ids(text, candidate_size=5)
    assert parsed == [3, 1, 0]
    assert complete_ranking(parsed, 5) == [3, 1, 0, 2, 4]
