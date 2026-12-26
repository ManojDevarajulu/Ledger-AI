import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# Ensure root on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.table_parser import TableParser
from src.hybrid_retriever import HybridRetriever
from src.math_verifier import DeterministicMathVerifier
from src.refusal_guard import CalibratedRefusalGuard
from src.sec_client import SECClient
from src.llm_agent import FinancialLLMAgent, FinancialSynthesis
from src.llm_client import LLMError

app = FastAPI(title="Ledger Financial RAG API", version="0.1.0")

# Hand-typed sample tables for the demo. They are not the benchmark.
DATA_PATH = Path(__file__).parent.parent / "data" / "demo_tables.jsonl"
RESULTS_PATH = Path(__file__).parent.parent / "results" / "summary.json"
STATIC_DIR = Path(__file__).parent / "static"

def load_cases() -> Dict[str, Dict[str, Any]]:
    cases = {}
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                c = json.loads(line)
                cases[c["case_id"]] = c
    return cases

CASES_CACHE = load_cases()
refusal_guard = CalibratedRefusalGuard()
sec_client = SECClient()
llm_agent = FinancialLLMAgent()

class LiveFilingRequest(BaseModel):
    ticker: str = Field(..., description="Stock ticker symbol, e.g. TSLA, NVDA, AAPL")

class QueryRequest(BaseModel):
    case_id: str = Field(..., description="Selected table ID")
    custom_query: Optional[str] = None

@app.get("/api/health")
def get_health():
    """Returns system status, active filings in cache, and SEC EDGAR client health."""
    return {
        "status": "HEALTHY",
        "cached_filings": len(CASES_CACHE),
        "edgar_cache_path": str(sec_client.cache_dir),
        "edgar_cache_files": len(list(sec_client.cache_dir.glob("*"))),
        "llm_engine": llm_agent.model if llm_agent.is_live_llm_enabled else "ledger-local-engine",
        "is_live_llm_active": llm_agent.is_live_llm_enabled,
        "version": "0.1.0"
    }

@app.get("/api/filings")
def get_filings():
    """Return available filings and preset questions for the UI."""
    filings = []
    for c_id, c in CASES_CACHE.items():
        filings.append({
            "case_id": c_id,
            "company": c["company"],
            "ticker": c["ticker"],
            "fiscal_year": c["fiscal_year"],
            "filing_type": c["filing_type"],
            "section": c["section"],
            "table_title": c["table_title"],
            "question": c["question"],
            "is_live_edgar": c.get("is_live_edgar", False)
        })
    return {"filings": filings}

@app.post("/api/filing/live")
def fetch_live_filing(req: LiveFilingRequest):
    """Fetch live Form 10-K directly from SEC EDGAR for any arbitrary ticker."""
    ticker = req.ticker.strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="Ticker symbol cannot be empty")

    meta = sec_client.get_latest_10k_metadata(ticker)
    if not meta:
        raise HTTPException(
            status_code=404,
            detail=f"Could not locate recent Form 10-K on SEC EDGAR for ticker '{ticker}'"
        )

    html = sec_client.fetch_filing_html(meta)
    if not html:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to download Form 10-K filing from SEC EDGAR for {ticker}"
        )

    tables = sec_client.extract_financial_tables(html, max_tables=5)
    if not tables:
        raise HTTPException(
            status_code=422,
            detail=f"No financial statement tables could be extracted from {ticker} Form 10-K"
        )

    best_table = max(tables, key=lambda t: t.get("num_data_cells", 0))
    case_id = f"live_{ticker.lower()}"

    try:
        parsed_table = TableParser.parse_html_table(
            html_content=best_table["html"],
            table_id=case_id,
            title=best_table["title"],
            section="Item 8 - Financial Statements",
            company=meta["company_name"],
            fiscal_year=int(meta["fiscal_year"]) if str(meta["fiscal_year"]).isdigit() else 2024,
            unit_scale="USD in millions"
        )
        md_table = parsed_table.to_markdown()
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"Could not parse the {ticker} table: {error}")

    case_entry = {
        "case_id": case_id,
        "company": meta["company_name"],
        "ticker": meta["ticker"],
        "fiscal_year": int(meta["fiscal_year"]) if str(meta["fiscal_year"]).isdigit() else 2024,
        "filing_type": meta["form"],
        "section": "Item 8 - Financial Statements",
        "table_title": best_table["title"],
        "table_markdown": md_table,
        "unit_scale": "USD in millions",
        "question": f"What was the total revenue or primary segment breakdown for {meta['ticker']} in FY{meta['fiscal_year']}?",
        "is_live_edgar": True,
        "accession_number": meta["accession_number"],
        "filing_date": meta["filing_date"]
    }

    CASES_CACHE[case_id] = case_entry
    return {
        "status": "SUCCESS",
        "case_id": case_id,
        "case": case_entry
    }

@app.post("/api/query")
def execute_query(req: QueryRequest):
    """Retrieve table rows, ask the model, and compute its formula in Python."""
    case = CASES_CACHE.get(req.case_id)
    if not case:
        raise HTTPException(status_code=404, detail="Filing case not found")

    query = req.custom_query.strip() if req.custom_query else case["question"]
    parsed = TableParser.parse_markdown_table(
        case["table_markdown"], case["case_id"], case["table_title"],
        case["section"], case["company"], case["fiscal_year"], case["unit_scale"]
    )
    results = HybridRetriever(parsed.to_contextual_chunks()).search_hybrid_rrf(query, top_k=5)
    context = "\n".join(result.text for result in results)

    response = {
        "query": query,
        "formula": None,
        "numeric_result": None,
        "cited_cells": [],
        "table_markdown": case["table_markdown"],
        "table_title": case["table_title"],
        "unit_scale": case["unit_scale"],
        "retrieved_chunk": context,
    }

    refusal = refusal_guard.evaluate(
        query=query,
        retrieved_context=context,
        retrieval_score=results[0].score if results else 0.0,
    )
    if refusal.should_refuse:
        return {**response, "status": "REFUSAL", "answer": refusal.refusal_message}

    try:
        synthesis = llm_agent.synthesize(
            query=query,
            retrieved_context=context,
            table_title=case["table_title"],
            company=case["company"],
            fiscal_year=case["fiscal_year"],
        )
    except (LLMError, ValueError) as error:
        return {**response, "status": "ERROR", "answer": f"The model call failed: {error}"}

    if synthesis.should_refuse:
        return {**response, "status": "REFUSAL", "answer": synthesis.refusal_reason or synthesis.narrative}

    response.update(
        answer=synthesis.narrative,
        formula=synthesis.formula,
        cited_cells=synthesis.cited_cells,
        status="UNVERIFIED",
    )
    if llm_agent.is_live_llm_enabled and synthesis.formula:
        computed = DeterministicMathVerifier.verify_and_compute(
            formula=synthesis.formula, cited_cells=synthesis.cited_cells, unit=""
        )
        if computed.status == "VERIFIED":
            response.update(status="CALCULATED", numeric_result=computed.formatted_result)
    return response

@app.get("/api/benchmark")
def get_benchmark():
    """Return the last saved benchmark run. Nothing is computed here."""
    if not RESULTS_PATH.exists():
        return {"model": None, "conditions": {}}
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

# Mount static frontend
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.get("/")
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "Ledger API online. Static UI folder initializing."}
