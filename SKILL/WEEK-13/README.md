# Week 13 — Comparing Information Retrieval Methods

## Aim
Compare TF-IDF, BM25 and Sentence-Transformers retrieval on course-material queries.

## Project structure
- `week13.py` — implementation and evaluation
- `data/documents.csv` — sample course notes (12 documents)
- `data/queries.csv` — test queries and relevant document IDs (10 queries)
- `results/` — generated evaluation reports and chart

## Setup (Windows / VS Code)
1. Open this extracted folder in VS Code.
2. Open Terminal: **Terminal → New Terminal**.
3. Create a virtual environment:
   `py -m venv .venv`
4. Activate it in PowerShell:
   `.\.venv\Scripts\Activate.ps1`
   If PowerShell blocks activation, use Command Prompt and run:
   `.venv\Scripts\activate.bat`
5. Install packages:
   `python -m pip install -r requirements.txt`

## Run
First run the lexical methods (does not download an ML model):
`python week13.py --skip-embeddings`

Run all three methods:
`python week13.py`

The first full run downloads `all-MiniLM-L6-v2`; an internet connection is required.
You can choose another Sentence-Transformers model with `--model MODEL_NAME`.

## Output
- `results/per_query.csv` — ranked results and metrics for every query
- `results/summary.csv` — average metrics by retrieval method
- `results/summary_by_type.csv` — average metrics by query type
- `results/mrr_by_type.png` — bar chart comparing MRR

## Metrics
- **P@1:** 1 if the first result is relevant, otherwise 0.
- **Recall@3:** relevant documents found in the first three divided by all relevant documents.
- **MRR:** reciprocal rank of the first relevant result.
- **nDCG@5:** ranking quality among the first five results, with higher-ranked relevant results weighted more.

## Notes
The supplied CSVs are a small demonstration dataset so the project runs immediately. Replace them with your actual course notes and manually verified relevance labels for a meaningful experiment. Timing depends on your computer and model warm-up.
