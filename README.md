# Legal AI Document Analyzer

ML-powered legal document analyzer combining a scikit-learn risk & clause classification suite with multi-provider LLM APIs (`google-genai` Gemini default, plus optional OpenAI, Anthropic, Groq, and Ollama fallbacks) and a compact interactive **Risk Level Chart**.

## Features

- **ML Models (`legal-ai/ml_models.py`)**
  - **Risk Level Ensemble**: `TF-IDF + LogisticRegression + RandomForest` predicting `Low` / `Medium` / `High` / `Critical`, overall risk score (`0–100`), class probabilities, per-category risk breakdown, and missing clauses.
  - **Clause Classifier**: `TF-IDF + MultinomialNB` tagging clauses with severity (`low` / `medium` / `high`).
  - **Key Sentences & Legal Terms**: TF-IDF cosine-centrality extractor and domain lexicon ranker.
  - **Document Comparison**: TF-IDF cosine similarity + shared/unique clause diff + risk comparison.
  - **Auto-persistence**: Trained pipelines are cached in `legal-ai/models/` via `joblib`.
- **Multi-LLM Service (`legal-ai/llm_service.py`)**
  - Uses the current `google-genai` SDK (`gemini-helium` default, `gemini-4-neon`, `gemini-4-carbon`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, plus `gemini-embedding-001` / `gemini-embedding-2`).
  - Optional providers via environment variables: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY`, `OLLAMA_BASE_URL`.
  - Grounded document context injection in `/chat` with deterministic local ML fallback.
- **Risk Level Chart**
  - Self-contained HTML5 Canvas chart inside the Risk Detection panel showing `Low`, `Medium`, `High`, and `Critical` probability bars, overall risk badge, and hover tooltips.

## Setup

1. Install dependencies:
   ```bash
   pip install -r legal-ai/requirements.txt
   ```
2. Copy the example env file and add your API key(s):
   ```bash
   cp legal-ai/.env.example legal-ai/.env
   ```
3. Run the server:
   ```bash
   python legal-ai/app.py
   ```
4. Open [http://localhost:5000](http://localhost:5000).

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Backend, ML engine, and LLM provider health |
| `GET` | `/api/models` | List available LLM & ML models and configuration status |
| `POST` | `/api/models/select` | Switch active LLM model (global or per session) |
| `GET` | `/api/ml/status` | ML model training metrics & persistence status |
| `POST` | `/upload` | Upload & analyze PDF, DOCX, or TXT documents |
| `GET` | `/api/documents` | List session documents with risk scores |
| `GET` | `/api/documents/<doc_id>` | Full document analysis bundle |
| `GET` | `/api/documents/<doc_id>/analyze` | ML terms, key sentences, clauses, and risk chart data |
| `GET` | `/api/documents/<doc_id>/risk` | Dedicated risk-level probability & category dataset |
| `GET` | `/api/documents/<doc_id>/clauses` | ML-classified clauses & severities |
| `POST` | `/api/risk/analyze` | Score arbitrary text with the ML risk ensemble |
| `POST` | `/api/documents/compare` | Similarity, clause diff, and risk comparison |
| `POST` | `/api/embeddings` | Generate embeddings via Gemini |
| `POST` | `/chat` | Grounded document Q&A with LLM + ML fallback |
