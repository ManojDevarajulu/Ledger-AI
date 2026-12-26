"""The benchmark must score only what the model produced, never the answer file."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src import financebench as fb
from src.llm_client import LLMError, parse_json_reply

QUESTION = {
    "financebench_id": "q1",
    "doc_name": "ACME_2022_10K",
    "question": "What is the FY2022 gross margin %?",
    "answer": "40.0%",
    "evidence": [{"evidence_page_num": 1}],
}
PAGES = [
    "Acme annual report. Business overview and risk factors.",
    "Consolidated statements of income FY2022 revenue 500 gross margin 200",
    "Legal proceedings and properties.",
]


def reply(payload):
    return lambda system, user: json.dumps(payload)


@pytest.mark.parametrize(
    "text,value",
    [("$1577.00", 1577.0), ("1.9%", 1.9), ("-0.02", -0.02), ("$1,616.00", 1616.0), ("(12.5)", -12.5), ("n/a", None)],
)
def test_parse_number(text, value):
    assert fb.parse_number(text) == value


def test_scoring_allows_one_percent_or_rounding_of_gold():
    assert fb.is_correct(1586.0, "$1577.00")
    assert not fb.is_correct(1600.0, "$1577.00")
    assert fb.is_correct(0.6649, "0.66")
    assert not fb.is_correct(0.68, "0.66")
    assert not fb.is_correct(None, "0.66")


def test_calculator_condition_computes_the_models_formula():
    row = fb.answer_question(QUESTION, "rag_calculator", PAGES, reply({"formula": "200 / 500 * 100"}), top_k=1)
    assert row["predicted"] == 40.0
    assert row["correct"] is True
    assert row["pages"] == [1]
    assert row["evidence_hit"] is True


def test_scaled_calculator_uses_formula_rules_without_double_scaling():
    q = {
        "financebench_id": "q_scale",
        "doc_name": "ACME_2022_10K",
        "question": "What is FY2022 revenue in USD billions?",
        "answer": "$8.70",
        "evidence": [{"evidence_page_num": 1}],
    }
    row = fb.answer_question(
        q,
        "table_rag_scaled_calculator",
        PAGES,
        reply({"source_unit": "millions", "target_unit": "billions", "formula": "8738 / 1000"}),
        top_k=1,
    )
    assert row["predicted"] == 8.738
    assert row["correct"] is True


def test_scaled_calculator_leaves_ratios_unscaled():
    row = fb.answer_question(
        QUESTION,
        "table_rag_scaled_calculator",
        PAGES,
        reply({"source_unit": "ratio", "target_unit": "ratio", "formula": "200 / 500 * 100"}),
        top_k=1,
    )
    assert row["predicted"] == 40.0
    assert row["correct"] is True


def test_pageindex_verified_calculator_navigates_and_self_corrects():
    replies = iter([
        json.dumps({"pages": [1]}),
        json.dumps({"source_unit": "millions", "target_unit": "percent", "reasoning": "draft", "formula": "200 / 500"}),
        json.dumps({"formula": "200 / 500 * 100"}),
    ])
    row = fb.answer_question(
        QUESTION,
        "pageindex_verified_calculator",
        PAGES,
        lambda system, user: next(replies),
        top_k=1,
    )
    assert row["pages"] == [1]
    assert row["evidence_hit"] is True
    assert row["predicted"] == 40.0
    assert row["correct"] is True


def test_wrong_model_output_is_scored_wrong():
    row = fb.answer_question(QUESTION, "rag_calculator", PAGES, reply({"formula": "200 / 400 * 100"}), top_k=1)
    assert row["predicted"] == 50.0
    assert row["correct"] is False


def test_prompt_never_contains_the_gold_answer():
    seen = []

    def ask(system, user):
        seen.append(system + user)
        return json.dumps({"answer": 1})

    for condition in fb.CONDITIONS:
        fb.answer_question(QUESTION, condition, PAGES, ask, top_k=2)
    assert all("40.0%" not in prompt for prompt in seen)


def test_conditions_differ_in_what_the_model_sees():
    seen = {}

    def ask_for(name):
        def ask(system, user):
            seen[name] = user
            return json.dumps({"answer": 40})
        return ask

    for condition in fb.CONDITIONS:
        fb.answer_question(QUESTION, condition, PAGES, ask_for(condition), top_k=1)
    assert "gross margin 200" not in seen["closed_book"]
    assert "gross margin 200" in seen["rag_direct"]
    assert "gross margin 200" in seen["oracle_calculator"]


def test_unreadable_reply_is_wrong_not_guessed():
    row = fb.answer_question(QUESTION, "rag_direct", PAGES, lambda s, u: "I am not sure", top_k=1)
    assert row["predicted"] is None
    assert row["correct"] is False


def test_api_failure_is_raised_not_scored():
    def ask(system, user):
        raise LLMError("quota")

    with pytest.raises(LLMError):
        fb.answer_question(QUESTION, "rag_direct", PAGES, ask, top_k=1)


def test_parse_json_reply_handles_fences_and_prose():
    assert parse_json_reply('```json\n{"answer": 2}\n```') == {"answer": 2}
    assert parse_json_reply('Sure. {"formula": "1+1"} Done.') == {"formula": "1+1"}
    assert parse_json_reply("no json here") is None


def test_embeddings_are_identical_across_python_processes():
    code = (
        "from src.hybrid_retriever import InMemDenseEmbedding as E;"
        "print(E().encode('net revenue gross margin').tolist())"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        ).stdout
        for seed in ("1", "2")
    }
    assert len(outputs) == 1


def test_refusal_guard_has_no_answers_to_test_questions_built_in():
    source = (ROOT / "src" / "refusal_guard.py").read_text(encoding="utf-8").lower()
    for term in ("copilot", "project titan", "prime subscriber"):
        assert term not in source


def test_run_resumes_and_never_records_failed_calls(tmp_path):
    from src import eval_runner

    out = tmp_path / "rows.jsonl"
    docs = {"ACME_2022_10K": PAGES}

    def failing(system, user):
        raise LLMError("quota")

    assert eval_runner.run([QUESTION], docs, failing, out, ["rag_direct"]) == 1
    assert eval_runner.load_rows(out) == []

    calls = []

    def working(system, user):
        calls.append(user)
        return json.dumps({"answer": 40})

    assert eval_runner.run([QUESTION], docs, working, out, ["rag_direct"]) == 0
    assert eval_runner.run([QUESTION], docs, working, out, ["rag_direct"]) == 0
    assert len(calls) == 1
    assert eval_runner.summarize(eval_runner.load_rows(out), total=1) == {
        "rag_direct": {"answered": 1, "total": 1, "correct": 1, "accuracy": 100.0, "evidence_recall": 100.0}
    }
