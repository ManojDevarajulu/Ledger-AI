import json
from pathlib import Path


def test_demo_tables_carry_no_answers():
    path = Path(__file__).parent.parent / "data" / "demo_tables.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 20
    for row in rows:
        assert row["table_markdown"] and row["question"]
        assert not {"formula", "ground_truth_number", "ground_truth_answer", "cited_cells"} & set(row)


if __name__ == "__main__":
    test_demo_tables_carry_no_answers()
