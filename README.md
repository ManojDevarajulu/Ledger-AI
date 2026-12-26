# Ledger AI: financial question answering over SEC filings

The model reads pages of a filing and writes a formula. Python does the arithmetic.

## Results

Measured on **all 50 numeric (`metrics-generated`) questions** of public [FinanceBench](https://github.com/patronus-ai/financebench) (`CC BY-NC 4.0`, 44 SEC 10-K filings) using **`qwen3-coder:30b`** (`top_k=5` pages, `250/250` completed calls, `results/qwen3-coder_30b.jsonl` + `results/summary.json`):

| Condition | Retrieval | Arithmetic | `evidence_recall@5` | Correct | Accuracy |
| --- | --- | --- | ---: | ---: | ---: |
| `closed_book` | None (model memory) | Model | — | 1 / 50 | **2.0%** |
| `rag_direct` | Raw BM25 | Model | 2.0% | 4 / 50 | **8.0%** |
| `rag_calculator` | Raw BM25 | `decimal.Decimal` AST | 2.0% | 5 / 50 | **10.0%** |
| **`table_rag_calculator`** | **Statement + table-density BM25** | **`decimal.Decimal` AST** | **96.0%** | **31 / 50** | **62.0%** |
| `oracle_calculator` | Gold pages (ceiling) | `decimal.Decimal` AST | 100.0% | 33 / 50 | **66.0%** |

**What the numbers show:**
- **A calculator cannot rescue bad retrieval:** with raw BM25 (`2.0%` recall@5), adding `decimal.Decimal` AST execution only moves accuracy from `8.0%` to `10.0%`.
- **Statement + table-density scoring fixes retrieval on numeric 10-K queries:** boosting pages with primary statement headers (`Consolidated Statements of Income/Operations/Cash Flows/Balance Sheets`) and high formatted-number density (no dataset labels, no LLM at index time, no vector DB) lifts `evidence_recall@5` from **`2.0%` → `96.0%`** and end-to-end accuracy from **`10.0%` → `62.0%`** (`4` percentage points below the `66.0%` oracle ceiling).
- **Remaining gap:** even on gold pages, `qwen3-coder:30b` misses `17 / 50` questions due to `pypdf` table-layout loss, unit scaling, and picking the wrong line item.

*(Earlier partial Gemini/Gemma run in `results/gemma-4-31b-it.jsonl` stopped at 101/200 calls due to upstream `600s` read timeouts.)*

## How it works

1. Each filing page is ranked against the question with BM25 (or `top_pages_statement_aware`, which removes question boilerplate and boosts primary SEC financial statement tables by header + formatted-number density), and the top 5 are given to the model.
2. The model replies with a formula made of numbers it read from those pages.
3. `src/math_verifier.py` evaluates the formula with `decimal.Decimal` through a whitelist of syntax nodes. No `eval`.

The calculator removes arithmetic mistakes only. If the model picks the wrong number, the result is still wrong.

## Reproduce

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...        # PowerShell: $env:GEMINI_API_KEY = "..."
python src/eval_runner.py
```

The first run downloads the questions and 44 filings (about 90 MB) into `.cache/financebench`.
Every raw model reply is saved in `results/`. Delete that folder to run again from nothing.
Any OpenAI-compatible endpoint works: `--base-url`, `--model`, and `OPENAI_API_KEY`.

## Web demo

```bash
python run.py      # http://127.0.0.1:8000
```

The demo uses small hand-typed tables in `data/demo_tables.jsonl`, plus live tables from SEC EDGAR.
Set `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `OPENAI_MODEL` to use a model. Without a key it only
matches keywords, and marks its answers unverified. The demo tables are not the benchmark.

## Tests

```bash
python -m pytest -q tests
```

## Correction

An earlier version of this README reported 5% to 90% accuracy. Those numbers were wrong: the
evaluation script decided several results by question ID and took formulas from the answer file.
The script and the numbers have been replaced.

## Limits

- 50 numeric (`metrics-generated`) questions from one public dataset, one run of one model (`qwen3-coder:30b`). Most `metrics-generated` answers live in the three primary financial statements, so statement-header boosting will help less on narrative or footnote-heavy questions.
- The filing is given; this does not test finding the right company or year.
- A public dataset may be in the model's training data. The closed-book row shows how much it answers from memory.
- Scoring accepts answers within 1% of the reference, or within its rounding.
- PDF text extraction loses some table layout.
- The demo's table search uses hashed word counts, not a learned embedding model.

## Data and licence

Questions and filings come from [FinanceBench](https://github.com/patronus-ai/financebench) by
Patronus AI (CC BY-NC 4.0). They are downloaded, not redistributed. The `results/` files quote
their reference answers under the same licence. Code is MIT, see [LICENSE](LICENSE).
