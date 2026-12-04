
# Substack AI Post Writer

A lightweight FastAPI + Gemini web app that scans RSS feeds for trending topics, matches your personal writing style, drafts an 800–1200 word Substack article through a two-pass humanization pipeline, and exports clean Markdown or rich text ready to paste into Substack.

---

## How It Works

1. **Trend & Topic Discovery**: Fetches recent snippets from your custom RSS feeds (or Hacker News + TechCrunch by default) and generates 5–6 structured article angles (`contrarian`, `practical_breakdown`, or `case_study`).
2. **Voice-Matched Drafting (2-Pass Pipeline)**:
   - **Pass 1 (`draft_article`)**: Combines your selected angle, optional personal anecdotes/notes, and `.md` writing samples into an 800–1200 word Markdown draft.
   - **Pass 2 (`humanize_draft`)**: Rewrites the draft to strip AI clichés, vary sentence rhythm, and match natural Substack phrasing.
3. **Preview & Export**: Live Markdown preview, word counter, **Copy Formatted Markdown** (copies both `text/plain` and `text/html` so headings and bold text paste cleanly into Substack), and **Download `.md`**.

---

## Project Structure

```text
substack-writer/
├── app/
│   ├── main.py                  # FastAPI app, CORS, and static frontend mount
│   ├── config.py                # Loads GEMINI_API_KEY and GEMINI_MODEL from .env
│   ├── routes/api.py            # /api/topics, /api/draft, /api/samples endpoints
│   ├── schemas/post_schema.py   # Pydantic request/response models
│   └── services/
│       ├── ai_service.py        # Gemini SDK client, topic angles, 2-pass drafting + fallback
│       ├── rss_service.py       # Parallel RSS fetching (5s timeout) & HTML sanitization
│       └── style_service.py     # Loads .md writing samples from storage/samples/
├── frontend/index.html          # Single-page Tailwind UI (vanilla JS)
├── storage/
│   ├── samples/                 # Optional .md samples of your writing voice
│   └── drafts/                  # Auto-saved generated .md drafts
├── tests/                       # Unit & API integration tests
├── .env.example                 # Environment variable template
└── requirements.txt             # Python dependencies
```

---

## Quick Start (Local)

### 1. Create a virtual environment and install dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Configure your Gemini API key

Copy `.env.example` to `.env` and add your Google AI Studio key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.1-flash-lite
```

*(If `GEMINI_MODEL` is omitted, the app defaults to `gemini-3.1-flash-lite` and automatically falls back across other Gemini Flash models on transient `503`/`504`/`429` errors.)*

### 3. Run the server

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

**macOS / Linux (or activated `.venv`):**
```bash
uvicorn app.main:app --reload --port 8000
```

Open:
- **App UI**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs

---

## Adding Your Writing Voice

To make drafts sound like you, add 1–3 Markdown files (`.md`) of your past articles into `storage/samples/`—or click **Voice samples** in the top-right header of the web UI to save samples directly. If no samples exist, the app uses a concise baseline profile.

---

## API Endpoints

- `POST /api/topics` — Fetches RSS feeds and returns 5–6 topic angles (`TopicRequest` -> `TopicResponse`).
- `POST /api/draft` — Generates a humanized Markdown draft, saves a copy in `storage/drafts/`, and returns `DraftResponse`.
- `GET /api/samples` — Lists `.md` writing samples in `storage/samples/`.
- `POST /api/samples` — Saves a new `.md` writing sample (accepts JSON `{ "filename", "content" }` or multipart `file`).

---

## Deploying to Vercel

Vercel detects [app/main.py](app/main.py) automatically as the FastAPI entrypoint.

1. Connect this GitHub repository to Vercel.
2. In **Vercel Project Settings -> Environment Variables**, add:
   - `GEMINI_API_KEY` = your Google AI Studio key
   - `GEMINI_MODEL` = `gemini-3.1-flash-lite` *(optional)*
3. Deploy. Because Vercel's deployment filesystem is read-only, generated drafts and runtime-uploaded samples automatically fall back to temporary storage (`/tmp/substack-writer`).

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```