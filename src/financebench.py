"""Benchmark on the numeric ("metrics-generated") questions of public FinanceBench.

The gold answer is read in exactly one place: scoring. Prompts are built only from
the question and pages of the filing.
"""

import re
from typing import Any, Callable, Dict, List, Optional

from rank_bm25 import BM25Okapi

from src.hybrid_retriever import simple_tokenize
from src.llm_client import parse_json_reply
from src.math_verifier import DeterministicMathVerifier

CONDITIONS = ("closed_book", "rag_direct", "rag_calculator", "table_rag_calculator", "oracle_calculator")
MAX_PAGE_CHARS = 6000

_STMT_HEADER_RE = re.compile(
    r"consolidated\s+(?:statements?\s+of\s+(?:income|operations|earnings|cash\s+flows?|comprehensive)|balance\s+sheets?)"
    r"|statements?\s+of\s+financial\s+position"
    r"|condensed\s+consolidated\s+(?:statements?|balance)",
    re.I,
)
_NUMERIC_CELL_RE = re.compile(r"\$?\(?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?")
_QUERY_STOPWORDS = frozenset({
    "what", "is", "the", "for", "in", "of", "to", "and", "as", "a", "an", "by", "from", "on", "at",
    "you", "are", "your", "assume", "that", "analyst", "answer", "following", "question", "only",
    "usd", "millions", "billions", "thousands", "end", "year", "over", "between", "company", "inc",
    "corp", "corporation", "using", "based", "information", "provided", "primarily", "drawing",
    "conclusions", "stated", "judgments", "off", "equity", "research", "investment", "banker",
    "public", "equities", "resource", "resources",
})

SYSTEM = (
    "You are a financial analyst answering a question about a company filing. "
    "Give the number in the units the question asks for. For percentages give 12.5, not 0.125. "
    "Reply with one JSON object and nothing else."
)
ASK_ANSWER = 'Reply as {"answer": <number>}.'
ASK_FORMULA = (
    'Reply as {"formula": "<arithmetic using only literal numbers, + - * / ** and parentheses>"}. '
    "Do not calculate it yourself and do not use names, commas or symbols inside the formula."
)


def parse_number(text: Any) -> Optional[float]:
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    match = re.search(r"(\()?\s*-?\$?\s*-?\d[\d,]*(?:\.\d+)?", str(text or ""))
    if not match:
        return None
    token = match.group(0)
    value = float(re.sub(r"[^\d.]", "", token))
    return -value if "-" in token or match.group(1) else value


def is_correct(predicted: Optional[float], gold: str) -> bool:
    """Within 1% of the gold number, or within its rounding."""
    target = parse_number(gold)
    if predicted is None or target is None:
        return False
    decimals = re.search(r"\.(\d+)", gold)
    rounding = 0.5 * 10 ** -(len(decimals.group(1)) if decimals else 0)
    return abs(predicted - target) <= max(rounding, 0.01 * abs(target)) + 1e-9


def top_pages(question: str, pages: List[str], k: int) -> List[int]:
    scores = BM25Okapi([simple_tokenize(page) or ["-"] for page in pages]).get_scores(simple_tokenize(question))
    return sorted(range(len(pages)), key=lambda i: scores[i], reverse=True)[:k]


def statement_boost(page_text: str) -> float:
    """Domain-general boost for primary SEC financial statement tables (no dataset labels used)."""
    head = page_text[:600]
    nums = len(_NUMERIC_CELL_RE.findall(page_text))
    boost = 0.0
    if _STMT_HEADER_RE.search(head):
        boost += 1.0
    elif _STMT_HEADER_RE.search(page_text):
        boost += 0.35
    if nums >= 20:
        boost += 0.6
    elif nums >= 10:
        boost += 0.3
    return boost


def top_pages_statement_aware(question: str, pages: List[str], k: int) -> List[int]:
    """BM25 over query content terms fused with financial-statement & table-density score."""
    tok_pages = [simple_tokenize(page) or ["-"] for page in pages]
    q_tokens = simple_tokenize(question)
    filtered = [t for t in q_tokens if t not in _QUERY_STOPWORDS and not re.fullmatch(r"(?:fy)?20\d{2}", t)] or q_tokens
    bm25_scores = BM25Okapi(tok_pages).get_scores(filtered)
    max_s = float(max(bm25_scores)) if len(bm25_scores) and max(bm25_scores) > 0 else 1.0
    combined = [0.45 * (float(bm25_scores[i]) / max_s) + 0.55 * statement_boost(pages[i]) for i in range(len(pages))]
    return sorted(range(len(pages)), key=lambda i: combined[i], reverse=True)[:k]


def evidence_pages(question: Dict[str, Any]) -> List[int]:
    return sorted({item["evidence_page_num"] for item in question["evidence"]})


def answer_question(
    question: Dict[str, Any],
    condition: str,
    pages: List[str],
    ask: Callable[[str, str], str],
    top_k: int = 5,
) -> Dict[str, Any]:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")

    gold_pages = evidence_pages(question)
    if condition == "closed_book":
        chosen: List[int] = []
    elif condition == "oracle_calculator":
        chosen = [i for i in gold_pages if 0 <= i < len(pages)]
    elif condition == "table_rag_calculator":
        chosen = top_pages_statement_aware(question["question"], pages, top_k)
    else:
        chosen = top_pages(question["question"], pages, top_k)

    excerpts = "".join(f"\n--- page {i} ---\n{pages[i][:MAX_PAGE_CHARS]}\n" for i in chosen)
    calculator = condition.endswith("calculator")
    user = (
        f"Filing: {question['doc_name']}\n{excerpts}\n"
        f"Question: {question['question']}\n{ASK_FORMULA if calculator else ASK_ANSWER}"
    )
    raw = ask(SYSTEM, user)

    reply = parse_json_reply(raw) or {}
    predicted = None
    if calculator and isinstance(reply.get("formula"), str):
        result = DeterministicMathVerifier.verify_and_compute(reply["formula"], unit="", precision=6)
        predicted = result.result if result.status == "VERIFIED" else None
    elif not calculator:
        predicted = parse_number(reply.get("answer"))

    return {
        "id": question["financebench_id"],
        "doc": question["doc_name"],
        "condition": condition,
        "predicted": predicted,
        "gold": question["answer"],
        "correct": is_correct(predicted, question["answer"]),
        "pages": chosen,
        "evidence_hit": bool(set(chosen) & set(gold_pages)),
        "raw": raw,
    }
