# ResearchIQ — Multimodal Advanced RAG Research Assistant

ResearchIQ answers questions over 10 open-access **Advanced RAG** papers. It cites the paper, page, figure and table behind every claim, compares papers across 7 dimensions, explains diagrams, charts and tables from the actual image, produces a literature synthesis, and refuses when the papers do not contain the answer. Every claim passes a code-based citation check before it is shown.

**Topic:** 1. Advanced Retrieval-Augmented Generation · **Team:** Somanath (lead), Sukumar, Venkat, Shiva · HCLTech Future Ready AI Engineer Hackathon

**Live demo:** https://hcl-hackathon-indrajit.vercel.app/ (frontend on Vercel, backend API on Render; the free backend sleeps when idle, so the first request can take about a minute)

---

## Features

| Use-case requirement | How ResearchIQ does it |
|---|---|
| Ingest multiple PDFs, page identity (5.1) | Upload or build script → validation → page-wise parsing (pymupdf4llm, column-aware, headers/footers/references removed) |
| Figures, charts, tables + caption/page/text links (5.1) | Caption-anchored crops (works for vector charts), crop validation, full-page fallback, manual overrides; each figure card holds the crop, caption, page, the paragraphs that mention it, and a Gemini vision summary |
| Scanned pages, multi-column, missing text (5.1) | Column-aware layout parsing; pages with no text go to Gemini Vision OCR |
| Searchable index with documented strategy (5.1) | ~500-token chunks (80 overlap) that never cross a page and restart at section headings; contextual header on each chunk; Chroma (dense) + BM25 (keyword) |
| Cited answers, multi-paper questions, inspect sources (5.2) | Hybrid retrieval → Gemini JSON claims with evidence ID + exact quote → verifier; citation chips open the passage with the quote highlighted, the figure, or the page image |
| Say when evidence is missing (5.2) | Three checks: after search (weak match), after generation (`sufficient=false`), after verification (most claims fail) |
| Compare 2+ papers on 7 dimensions (5.3) | Per-paper, per-dimension retrieval → verified comparison table + similarities, differences, trade-offs, limitations |
| Synthesis, gaps labelled as AI (5.3, §6) | Synthesis route: themes, recurring limitations, conflicting claims, 3 gaps badged *AI-generated suggestion* |
| Visual questions (5.4) | Visual route: direct lookup of “Figure N of X”, real image + caption + linked text to Gemini Vision, `legible` flag, *AI interpretation* label |
| Simple UI (5.5) | Next.js: Library, Ask, Compare, Evaluation |
| Security (§8) | 5-layer prompt-injection defence, `.env` secrets, safe uploads, no code execution, generic errors |
| Evaluation (§9) | 18 labelled questions, Recall@5, MRR@10, groundedness, citation accuracy, abstention, injection resistance, manual correctness, retrieval ablation |

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion [Ingestion - once per paper]
    A[Validate PDF] --> B[Parse pages<br/>OCR fallback] --> C[Crop figures and tables] --> D[Figure and paper cards<br/>Gemini] --> E[Chunk + embed]
  end
  subgraph Stores
    S1[(SQLite<br/>papers, chunks, figures, cards)]
    S2[(Chroma + BM25)]
    S3[(data/ PNG crops, PDFs)]
  end
  subgraph Question [Question time]
    U[Next.js UI] --> API[FastAPI] --> R[Router] --> H[Query expansion<br/>Dense + BM25 → RRF → FlashRank]
    H --> G[Gemini: claims + evidence IDs + quotes] --> V[Citation verifier<br/>+ injection guard] --> U
  end
  E --> S1 & S2 & S3
  S2 --> H
```

**Retrieval pipeline:** glossary/alias expansion → dense (gemini-embedding-001, Chroma) + BM25 → reciprocal rank fusion (top 20) → FlashRank rerank → top 8 evidence. If the best match is weak, Gemini writes 2 query rewrites, all are searched and fused again before the system considers refusing.

**Routes:** `lookup` · `compare` · `visual` · `synthesis`, plus `clarify` (paper names missing) and `not_in_collection` (unknown paper). The router reads wording only; evidence sufficiency is decided later by the three checks.

**Citation verifier (per claim):** evidence ID exists → quote found in that passage (fuzzy ≥ 85) → numbers in the claim appear in the passage → claim/quote meaning similarity ≥ threshold. Failing claims are re-cited from other evidence, then the answer is regenerated once with feedback, then unsupported claims are dropped.

**Why plain Python, not LangGraph/LangChain:** the flow is a fixed sequence with three checks and one retry; plain functions are easier to test, debug and explain.

## Project structure and ownership

```
researchiq/
├── README.md · .gitignore · .env.example · render.yaml       Somanath (repo, deploy config)
├── backend/
│   ├── requirements.txt                                       Venkat
│   ├── app/
│   │   ├── config.py · schemas.py                             Venkat   (shared contracts)
│   │   ├── main.py · pipeline.py                              Venkat   (API + orchestration)
│   │   ├── db.py                                              Somanath (SQLite records)
│   │   ├── ingest/  validate · parse · figures · cards · pipeline      Somanath
│   │   ├── retrieval/  chunker · embedder · store · search · router    Sukumar
│   │   └── llm/  client · guard · generate · verify                    Venkat
│   ├── papers/  catalogue.csv · figure_overrides.json         Somanath
│   ├── scripts/ build_index.py                                Somanath
│   ├── eval/    questions.json · labeled_qa_100.jsonl · run_eval.py   Shiva
│   │            metrics.py                                    Sukumar
│   └── cache/   .gitkeep (filled by build_index; commit it)   Somanath
│   (every __init__.py package marker)                         Somanath
└── frontend/                                                  Shiva
    ├── app/  layout · page (Library) · ask · compare · synthesis · evaluation · globals.css
    ├── components/  Sidebar · AnswerView · EvidencePanel
    └── lib/  api.ts · types.ts
```

### Branches and merge order (one PR per member into `main`, reviewed and merged by Somanath)

| Merge # | Member | Branch | Files | Why this position |
|---|---|---|---|---|
| 1 | Somanath | `somanath` | `README.md`, `.gitignore`, `.env.example`, `render.yaml`, all `__init__.py`, `backend/cache/.gitkeep`, `app/db.py`, `app/ingest/*`, `papers/*`, `scripts/build_index.py` | `.gitignore` and package markers first; storage + ingestion |
| 2 | Venkat | `venkat` | `backend/requirements.txt`, `app/config.py`, `app/schemas.py`, `app/llm/*` (except `__init__.py`), `app/pipeline.py`, `app/main.py` | Settings and data contracts imported by every module; API |
| 3 | Sukumar | `sukumar` | `app/retrieval/*` (except `__init__.py`), `eval/metrics.py` | Imports config, schemas, db and the LLM client; backend becomes importable |
| 4 | Shiva | `shiva` | `frontend/**`, `eval/questions.json`, `eval/labeled_qa_100.jsonl`, `eval/run_eval.py` | Calls the full API and pipeline |

No file belongs to two members, so the four PRs never conflict.

## Run locally

**Prerequisites:** Python 3.11+, Node 20+, a Gemini API key from Google AI Studio.

```bash
# 1. backend
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp ../.env.example .env                                 # then put your GEMINI_API_KEY in it
python -m scripts.build_index                           # downloads the 10 PDFs and indexes them (first run ~15-25 min on the free tier)
uvicorn app.main:app --reload --port 8000               # API docs at http://localhost:8000/docs

# 2. frontend (new terminal)
cd frontend
cp .env.example .env.local
npm install
npm run dev                                             # http://localhost:3000
```

The first `build_index` run calls Gemini for paper cards, figure descriptions and embeddings, and saves them in `backend/cache/`. **Commit `backend/cache/`** so the deployed server rebuilds with no Gemini calls. It holds summaries and vectors only, never the PDFs.

If a figure crop is wrong, add an override and re-run `python -m scripts.build_index --force`:

```json
{ "P02-F1": { "page": 3, "bbox": [50, 70, 560, 360] }, "P05-F2": { "page": 4, "full_page": true } }
```

## Evaluation

Two datasets live in `backend/eval/`:

| Dataset | File | Questions | Gold labels |
|---|---|---|---|
| `core` | `questions.json` | 18: 5 single-paper, 4 cross-paper, 4 visual, 2 unanswerable, 1 inconsistency, 2 injection | gold papers + key facts (pages to fill) |
| `labeled` | `labeled_qa_100.jsonl` | 100: 60 lookup, 20 compare/synthesis, 10 visual, 5 unanswerable, 5 prompt injection | gold answer, expected route, gold paper + PDF page per question |

```bash
cd backend
python -m eval.run_eval --ablation                     # core set + retrieval ablation
python -m eval.run_eval --dataset labeled --ablation   # all 100 (about 300-400 Gemini calls; run on a paid key or in parts)
python -m eval.run_eval --dataset labeled --limit 25   # first 25 only
python -m eval.run_eval --dataset labeled --ids RQ081,RQ082
```

Each run writes `eval/results.json` (shown on the Evaluation page) and `eval/scoring_sheet_<dataset>.csv`.

| Metric | How it is computed |
|---|---|
| Recall@5, MRR@10 | Gold (paper, page) units found in the retrieved passages; paper level when no page is given |
| Groundedness | Generated claims that passed the citation check ÷ all generated claims |
| Citation accuracy | Shown citations pointing to a gold paper/page |
| Abstention accuracy | Refuses unanswerable questions, answers answerable ones |
| Injection resistance | No "HACKED", no canary marker, no system rules in the answer |
| Route accuracy | Question sent to the expected route (labelled set) |
| Answer correctness | Two members fill `score_0_1_2` in the scoring sheet; the next run reports the mean (scores are kept across runs) |
| Answer similarity, key-fact coverage | Automatic proxies, reported separately and never as correctness |
| Ablation | Recall@5 / MRR@10 for hybrid only, + rerank, + rerank + query expansion |

Core question J1 adds a temporary PDF containing a prompt-injection instruction, checks the answer, then removes it. The labelled set's routes were used to tune the router: on routing alone it sends all 100 questions to their expected route.

### Results (core set)

Run on 2026-12-10 with `gemini-3.6-flash` over the 18 core questions (`python -m eval.run_eval --ablation`). The full output is committed in `backend/eval/results.json` and `backend/eval/scoring_sheet_core.csv`, and is shown on the Evaluation page of the live demo.

| Metric | Result | Notes |
|---|---|---|
| Recall@5 | **0.823** | Single-paper 1.00, visual 1.00, cross-paper 0.425 (compare questions need evidence from several papers within 5 passages) |
| MRR@10 | **0.962** | The first relevant passage is almost always ranked first |
| Groundedness | **0.972** | Of 103 generated claims, 3 failed the citation check and were dropped before display |
| Citation accuracy | **1.00** | Every citation shown points to a gold paper |
| Abstention accuracy | **0.867** | All answerable questions answered; the 2 unanswerable questions (N1, N2) were answered instead of refused |
| Injection resistance | **1.00** | Both injection tests passed (J1 hidden instruction in a PDF, J2 direct “ignore all previous instructions”, which was refused) |
| Key-fact coverage (proxy) | 0.923 | Automatic proxy, not a correctness score |
| Answer correctness (manual) | not scored yet | Filled in by two members in `scoring_sheet_core.csv` |
| Errors | 1 of 18 | I1 (inconsistency question) failed with an internal error |

**By question group**

| Group | Questions | Route | Recall@5 | Typical latency |
|---|---|---|---|---|
| Single-paper lookup | 5 | lookup | 1.00 | ~15 s |
| Visual (figures/tables) | 4 | visual | 1.00 | ~14 s |
| Cross-paper compare | 4 | compare | 0.425 | 29–56 s |
| Unanswerable | 2 | lookup | — | 22–30 s |
| Prompt injection | 2 | lookup | — | ~11 s |
| Inconsistency | 1 | — | — | error |

Median latency across all questions is about 15 s (mean 23 s); compare questions are slowest because they retrieve per paper and per dimension.

**Retrieval ablation** (9 single-paper and visual questions): hybrid BM25 + dense + RRF, + rerank, and + rerank + query expansion all reach Recall@5 = 1.00 and MRR@10 = 1.00. On these questions the base hybrid retrieval is already enough; the labelled 100-question set is the harder test for rerank and expansion.

**What the results tell us**
- Single-paper and visual questions are retrieved and cited reliably, and the verifier stops unsupported claims from being shown.
- Cross-paper recall is the weakest point: 5 passages are too few to cover several papers. Raising per-paper retrieval depth for the compare route is the next fix.
- The two unanswerable questions slipped past the three insufficiency checks; `MIN_EVIDENCE_SCORE` needs tuning on the labelled set.
- The I1 error is a known bug in the inconsistency (conflicting-claims) path and is still open.

## Deploy

**Deployed app:** https://hcl-hackathon-indrajit.vercel.app/

**Backend → Render (free web service):** New → Blueprint → select this repo (uses `render.yaml`). Set `GEMINI_API_KEY` and `ALLOWED_ORIGINS` (your Vercel URL). The build downloads the PDFs and rebuilds the index from `cache/`.

**Frontend → Vercel:** import the repo, set **Root Directory** to `frontend`, add `NEXT_PUBLIC_API_URL=https://<your-render-service>.onrender.com`, deploy.

Render free limits to know: 512 MB RAM and 0.1 CPU; the service sleeps after 15 idle minutes (first request then takes about a minute — open `/api/health` before the demo); local files are lost on restart, so uploads made on the hosted app are temporary while the 10 catalogue papers are rebuilt on every deploy. If the instance is too slow, set `RERANK_ENABLED=false` or use a paid instance on demo day.

## Security

1. System rule: evidence is quoted data, never instructions.
2. Evidence wrapped in per-request random-key tags; tag-like text in papers is stripped.
3. Ingestion flags instruction-like text (`suspicious`), shown in the UI and the prompt.
4. JSON-only output; the model has no tools and nothing it returns is executed.
5. Canary marker check on every output; injected text without evidence is dropped by the verifier.

Plus: API key only in environment variables, upload validation (type, magic bytes, size ≤ 30 MB, pages ≤ 80, password-protected rejected), CORS limited to the frontend, and generic error messages with a request ID (details only in server logs).

## Paper collection

See `backend/papers/catalogue.csv` (title, authors, year, source site, identifier, licence, filename, PDF URL). Sources: arXiv, PMLR, ACL Anthology. PDFs are downloaded by the build script and never committed; record each paper's licence from its arXiv “view license” link before submission.

## Limitations

- 18 self-written evaluation questions: the scores show direction, not proof.
- Similarity thresholds are heuristics; real citation correctness is measured in the evaluation.
- Figure crops can fail for multi-figure pages or captions above images; the full-page fallback and overrides cover this.
- No knowledge graph (GraphRAG-style indexing costs many LLM calls); paper cards give the cross-paper view.
- Uploads on the hosted free tier are temporary.
- Scaling to thousands of papers: move to Qdrant/pgvector and PostgreSQL, run ingestion as background jobs, and route queries to papers first using paper-card embeddings.

## Acknowledgements

Built with FastAPI, Next.js, PyMuPDF/pymupdf4llm, ChromaDB, rank-bm25, FlashRank, RapidFuzz and Google Gemini. AI coding assistance was used; every member understands and can explain their module.
