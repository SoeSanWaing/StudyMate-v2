# StudyMate v2

A notebook-based, multimodal RAG study assistant built by **Soe San**. Upload your lecture PDFs and handwritten notes into private per-user notebooks to ask grounded questions with clickable page citations, generate summaries and quizzes, translate English to Chinese, and verify handwritten notes against your sources.

## Key Features
- **Private Notebooks & Accounts:** Google/Microsoft login via `st.login` (OpenID Connect) with Supabase storage and row-level isolation per user and notebook.
- **Grounded RAG Chat:** Retrieval scoped to the active notebook and selected sources via Pinecone (`studymate` index, integrated `text-embedding-3-large` at 1024 dims). Includes a relevance gate so off-topic questions return *"not covered"* with no sources listed.
- **Clickable Citations & Source Preview:** Rendered PDF page previews via PyMuPDF (`preview.py`) with cited extracts shown side by side.
- **Study Tools:** On-demand topic summaries, multiple-choice quizzes (with source page citations), and English-to-Chinese translation.
- **Handwritten Notes Checker:** Transcribes note photos with `[?]` uncertainty markers (NVIDIA vision primary + optional Google Gemini backup), lets you edit the transcript, checks claims against your notebook sources, and lists missing points.

## Project Structure
```text
studymate-v2/
├── app.py                # Main Streamlit dashboard
├── auth.py               # OIDC login & owner_id helpers
├── config.py             # Environment & app configuration
├── data_store.py         # Supabase database & storage client
├── store.py              # Pinecone vector store wrapper (isolated per owner/notebook)
├── nvidia_client.py      # NVIDIA NIM OpenAI-compatible client
├── preview.py            # PDF page rendering & citation viewer
├── quotas.py             # Per-user / per-notebook limits
├── rate_limit.py         # API rate limiting & backoff
├── modes.py              # App mode definitions
├── probe_models.py       # Utility to check live model endpoints
├── graph/                # LangGraph router & orchestration
├── ingest/               # PDF extraction, chunking & topic caching
├── rag/                  # Retriever, relevance gate, answer generation & suggestions
├── tools/                # Quiz, summary & translation modules
├── vision/               # Image preprocessing, transcription & Gemini fallback
├── supabase/             # Database schema (schema.sql)
├── eval/                 # Evaluation scripts / datasets
├── tests/                # Automated offline tests
├── .env.example          # Environment variable template
├── pytest.ini            # Pytest configuration
└── requirements.txt      # Python dependencies
```

## Setup & Installation

### 1. Prerequisites
- Python **3.11** or **3.12**
- A **Pinecone** index named `studymate` (integrated embedding: `chunk_text` with `text-embedding-3-large`, 1024 dims, cosine, namespace `notes`)
- A **Supabase** project configured with `supabase/schema.sql`
- An **NVIDIA NIM** API key (and optional **Google Gemini** API key for backup vision)

### 2. Install Dependencies
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment
Copy `.env.example` to `.env` and fill in your keys (never commit `.env`):
- `NVIDIA_API_KEY`
- `PINECONE_API_KEY`, `PINECONE_INDEX=studymate`, `PINECONE_NAMESPACE=notes`
- `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`
- `GEMINI_API_KEY` *(optional backup for handwritten notes transcription)*

Configure OIDC secrets for `st.login` in `.streamlit/secrets.toml` (not committed).

### 4. Run Locally
```bash
streamlit run app.py
```

## Running Tests
```bash
pytest
```

## Privacy & Notes
- `.env`, `.streamlit/secrets.toml`, `uploads/`, and local caches are excluded via `.gitignore`.
- Use only public or approved study material when deploying or showcasing.

