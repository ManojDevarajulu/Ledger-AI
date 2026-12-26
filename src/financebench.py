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

CONDITIONS = (
    "closed_book",
    "rag_direct",
    "rag_calculator",
    "table_rag_calculator",
    "table_rag_scaled_calculator",
    "pageindex_verified_calculator",
    "oracle_calculator",
)
MAX_PAGE_CHARS = 6000
MAX_PAGEINDEX_CHARS = 10000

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
ASK_SCALED_FORMULA = (
    "First read the table header for the reporting scale (e.g. 'in thousands', 'in millions', 'in billions') "
    "and check the exact unit the question asks for.\n"
    'Reply as {"source_unit": "ones|thousands|millions|billions|percent|ratio", '
    '"target_unit": "ones|thousands|millions|billions|percent|ratio", '
    '"reasoning": "<one short sentence citing the exact table scale and line items>", '
    '"formula": "<arithmetic using only literal numbers, + - * / ** and parentheses>"}.\n'
    "Rules:\n"
    "- Convert units directly inside the formula (e.g. thousands->millions: x / 1000; millions->billions: x / 1000).\n"
    "- Report outflows like capital expenditures or cash dividends as positive numbers unless a net change is asked.\n"
    "- If target_unit is \"percent\" (margin, growth rate, CAGR), multiply by 100 (give 12.5, not 0.125). "
    "If target_unit is \"ratio\" (turnover, ROA, payout ratio), do NOT multiply by 100.\n"
    "- Only when a formula calls for an average in the denominator, wrap it in parentheses: "
    "num / ((x + y) / 2), NOT num / (x + y) / 2.\n"
    "- For an N-year average of a margin or ratio, average each year's ratio: "
    "((n1 / d1) + (n2 / d2) + (n3 / d3)) / 3.\n"
    "- Do not calculate the final number yourself, and do not use names, commas, or currency symbols inside formula."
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


ASK_SELECT_PAGES = (
    "You are navigating a filing's page index (like a table of contents) to answer a financial question.\n"
    "Select up to {k} page numbers most likely to contain the exact tables or notes needed.\n"
    'Reply as {{"pages": [<int>, ...]}} and nothing else.'
)
ASK_VERIFY_FORMULA = (
    "Review the draft formula and Python-computed result against the filing excerpts below.\n"
    "Check every item carefully:\n"
    "1. Are the exact requested fiscal years used (not shifted by one year)?\n"
    "2. Are the exact line items used from the right statement (year-end vs average, revenue vs net income, etc.)?\n"
    "3. Does the formula contain ONLY literal numbers (no variable names or text)?\n"
    "4. Check math definition: N-year average divides by N; CAGR subtracts 1; "
    "average of margins averages each year's ratio; average denominator uses num / ((x + y) / 2).\n"
    "5. Check unit/scale conversion (thousands->millions /1000, millions->billions /1000, percent *100, ratio no *100).\n"
    "6. Outflows (capex, dividends) are reported as positive unless net change is asked.\n"
    'Reply with {"formula": "<verified or corrected literal formula>"} and nothing else.'
)


def build_page_index(pages: List[str], max_entries: int = 80) -> str:
    """Build a compact PageIndex-style directory of table-bearing and heading pages."""
    ranked = []
    for idx, text in enumerate(pages):
        nums = len(_NUMERIC_CELL_RE.findall(text))
        header_match = _STMT_HEADER_RE.search(text[:800]) or _STMT_HEADER_RE.search(text)
        if not header_match and nums < 8:
            continue
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        title = " | ".join(lines[:3])[:140]
        score = (10 if _STMT_HEADER_RE.search(text[:600]) else 0) + (3 if header_match else 0) + min(nums, 40) / 10.0
        ranked.append((score, idx, title, nums))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    chosen = sorted(ranked[:max_entries], key=lambda item: item[1])
    return "\n".join(f"p{idx}: {title} [nums={nums}]" for _, idx, title, nums in chosen)


def navigate_pages(
    question: str,
    pages: List[str],
    ask: Callable[[str, str], str],
    top_k: int,
) -> List[int]:
    """Select candidate pages by reasoning over the compact page directory (PageIndex style)."""
    directory = build_page_index(pages)
    if directory:
        prompt = (
            f"Question: {question}\n\n"
            f"Filing page index:\n{directory}\n\n"
            f"{ASK_SELECT_PAGES.format(k=top_k)}"
        )
        reply = parse_json_reply(ask(SYSTEM, prompt)) or {}
        raw_pages = reply.get("pages")
        if isinstance(raw_pages, list):
            picked: List[int] = []
            for item in raw_pages:
                if isinstance(item, int) and 0 <= item < len(pages) and item not in picked:
                    picked.append(item)
                elif isinstance(item, str) and item.lstrip("pP").isdigit():
                    num = int(item.lstrip("pP"))
                    if 0 <= num < len(pages) and num not in picked:
                        picked.append(num)
            if picked:
                return picked[:top_k]
    return top_pages_statement_aware(question, pages, top_k)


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
    elif condition == "pageindex_verified_calculator":
        chosen = navigate_pages(question["question"], pages, ask, top_k)
    elif condition in ("table_rag_calculator", "table_rag_scaled_calculator"):
        chosen = top_pages_statement_aware(question["question"], pages, top_k)
    else:
        chosen = top_pages(question["question"], pages, top_k)

    page_limit = MAX_PAGEINDEX_CHARS if condition == "pageindex_verified_calculator" else MAX_PAGE_CHARS
    excerpts = "".join(f"\n--- page {i} ---\n{pages[i][:page_limit]}\n" for i in chosen)
    calculator = condition.endswith("calculator")
    scaled = condition in ("table_rag_scaled_calculator", "pageindex_verified_calculator")
    prompt_rule = ASK_SCALED_FORMULA if scaled else (ASK_FORMULA if calculator else ASK_ANSWER)
    user = f"Filing: {question['doc_name']}\n{excerpts}\nQuestion: {question['question']}\n{prompt_rule}"
    raw = ask(SYSTEM, user)

    reply = parse_json_reply(raw) or {}
    predicted = None
    if calculator and isinstance(reply.get("formula"), str):
        result = DeterministicMathVerifier.verify_and_compute(reply["formula"], unit="", precision=6)
        predicted = result.result if result.status == "VERIFIED" else None
        if condition == "pageindex_verified_calculator":
            draft_formula = reply["formula"]
            draft_reasoning = str(reply.get("reasoning") or "")
            draft_val = predicted if predicted is not None else "INVALID_FORMULA"
            verify_user = (
                f"Filing: {question['doc_name']}\n{excerpts}\n"
                f"Question: {question['question']}\n\n"
                f"Draft reasoning: {draft_reasoning}\n"
                f"Draft formula: {draft_formula}\n"
                f"Python-computed result: {draft_val}\n\n"
                f"{ASK_VERIFY_FORMULA}"
            )
            verify_raw = ask(SYSTEM, verify_user)
            verify_reply = parse_json_reply(verify_raw) or {}
            if isinstance(verify_reply.get("formula"), str):
                checked = DeterministicMathVerifier.verify_and_compute(verify_reply["formula"], unit="", precision=6)
                if checked.status == "VERIFIED":
                    predicted = checked.result
                    raw = verify_raw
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
