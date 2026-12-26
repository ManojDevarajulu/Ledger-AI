"""Run the public FinanceBench numeric questions against a real model.

    python src/eval_runner.py --data .cache/financebench --model gemma-4-31b-it

Downloads the questions and filings (CC BY-NC 4.0, not redistributed here),
asks the model, and writes every raw reply to results/<model>.jsonl. Finished
rows are skipped on the next run, and failed API calls are never scored.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List

import httpx

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src import financebench as fb
from src.llm_client import ChatClient, LLMError

SOURCE = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"


def fetch(url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=300) as response:
        response.raise_for_status()
        with open(partial, "wb") as handle:
            for block in response.iter_bytes():
                handle.write(block)
    partial.replace(target)


def load_questions(data: Path) -> List[Dict[str, Any]]:
    path = data / "questions.jsonl"
    fetch(f"{SOURCE}/data/financebench_open_source.jsonl", path)
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return [row for row in rows if row["question_type"] == "metrics-generated"]


def load_pages(data: Path, doc: str) -> List[str]:
    cache = data / "text" / f"{doc}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    pdf = data / "pdfs" / f"{doc}.pdf"
    fetch(f"{SOURCE}/pdfs/{doc}.pdf", pdf)
    from pypdf import PdfReader

    pages = [page.extract_text() or "" for page in PdfReader(pdf).pages]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(pages), encoding="utf-8")
    return pages


def load_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run(
    questions: List[Dict[str, Any]],
    docs: Dict[str, List[str]],
    ask: Callable[[str, str], str],
    out: Path,
    conditions: List[str],
    top_k: int = 5,
    workers: int = 4,
) -> int:
    """Answer everything not yet in `out`. Returns the number of failed calls."""
    done = {(row["id"], row["condition"]) for row in load_rows(out)}
    todo = [(q, c) for q in questions for c in conditions if (q["financebench_id"], c) not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool, open(out, "a", encoding="utf-8") as handle:
        jobs = [pool.submit(fb.answer_question, q, c, docs[q["doc_name"]], ask, top_k) for q, c in todo]
        for number, job in enumerate(as_completed(jobs), 1):
            try:
                row = job.result()
            except LLMError as error:
                failed += 1
                print(f"[{number}/{len(jobs)}] call failed: {error}", flush=True)
                continue
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            print(f"[{number}/{len(jobs)}] {row['condition']} {row['id']} correct={row['correct']}", flush=True)
    return failed


def summarize(rows: List[Dict[str, Any]], total: int) -> Dict[str, Dict[str, Any]]:
    summary = {}
    for condition in fb.CONDITIONS:
        mine = [row for row in rows if row["condition"] == condition]
        if not mine:
            continue
        correct = sum(row["correct"] for row in mine)
        hits = sum(row["evidence_hit"] for row in mine)
        summary[condition] = {
            "answered": len(mine),
            "total": total,
            "correct": correct,
            "accuracy": round(100 * correct / len(mine), 1),
            "evidence_recall": None if condition == "closed_book" else round(100 * hits / len(mine), 1),
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / ".cache" / "financebench")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gemma-4-31b-it"))
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", GEMINI_BASE))
    parser.add_argument("--conditions", nargs="+", default=list(fb.CONDITIONS), choices=fb.CONDITIONS)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    key = os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        parser.error("Set OPENAI_API_KEY or GEMINI_API_KEY")

    questions = load_questions(args.data)[: args.limit]
    docs = {}
    for doc in sorted({q["doc_name"] for q in questions}):
        docs[doc] = load_pages(args.data, doc)
        print(f"loaded {doc}: {len(docs[doc])} pages", flush=True)

    name = args.model.replace("/", "_").replace(":", "_")
    out = ROOT / "results" / f"{name}.jsonl"
    failed = run(questions, docs, ChatClient(args.base_url, key, args.model), out, args.conditions, args.top_k, args.workers)

    summary = {
        "model": args.model,
        "dataset": "FinanceBench open source, metrics-generated subset (CC BY-NC 4.0)",
        "top_k": args.top_k,
        "conditions": summarize(load_rows(out), len(questions)),
    }
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if failed:
        print(f"{failed} calls failed. Run the same command again to finish.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
