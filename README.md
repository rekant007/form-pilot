# FormPilot — Google Form Auto-Filler

A local full-stack Python web application built with **FastAPI** and **Playwright** that stores your personal profile details in `profile.json` and automatically fills out any Google Form (`/viewform`) in a visible Chromium browser (`headless=False`).

## Features

- **Multi-Page Responsive Workspace:** Sidebar navigation (with mobile slide-over drawer and bottom tab bar) across **Auto-Fill Runner**, **Personal Profile**, **Run History**, and **Vector DB**.
- **Persistent Local Profile (`profile.json`):** Save standard details (Full Name, Email, Phone Number, City, College/Company Name, Roll Number/ID, Course/Degree, Branch/Department, Semester, Section, Bus Route, LinkedIn, GitHub, Portfolio) plus unlimited dynamic **Custom Key-Value Pairs** (e.g., `CGPA`, `Graduation Year`, `Gender`).
- **Hybrid Keyword + ChromaDB Vector Matching:** Combines keyword/fuzzy matching with a persistent **ChromaDB** vector store (`.chroma_db/`) of 384-dim embeddings so paraphrased questions (e.g., `"Where do you currently pursue your studies?"` -> `College/Company Name`) match semantically, and lets you teach custom question-to-field mappings directly from the UI.
- **Full Input Support:** Handles short-answer text inputs, paragraph textareas, radio buttons, checkboxes, and Google Forms ARIA dropdowns.
- **Multi-Page Forms & Flexible Submission:** Advances via **Next** when required fields on the current page are filled, pauses on the final page for review (**Fill Only**) with a **Submit Form Now** button right on the dashboard, or submits automatically (**Auto-Submit**).
- **Run History & Persistent Browser Session:** Tracks recent runs in `history.json` for 1-click URL reloading, and uses `.browser_profile` so Google Sign-In sessions are remembered across runs.

## Project Structure

```text
.
├── app.py               # FastAPI server and API endpoints (/api/profile, /api/autofill, /api/history, /api/vector-*)
├── filler.py            # Playwright Chromium automation and hybrid field matching
├── vector_store.py      # ChromaDB persistent vector database and local semantic embeddings
├── templates/
│   └── index.html       # Multi-page responsive dashboard UI
├── static/
│   └── style.css        # Responsive layout and styling
├── requirements.txt     # Python dependencies (fastapi, uvicorn, playwright, chromadb)
├── .gitignore           # Excludes .venv, .chroma_db, profile.json, history.json, and .browser_profile
└── README.md
```

## Setup & Run Instructions

### Windows (PowerShell)

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install Python dependencies (`fastapi`, `uvicorn`, `playwright` — or `requirements-local.txt` to also include ChromaDB):**
   ```powershell
   pip install -r requirements-local.txt
   ```

3. **Install Playwright Chromium browser:**
   ```powershell
   playwright install chromium
   ```

4. **Start the local server:**
   ```powershell
   uvicorn app:app --host 127.0.0.1 --port 8000
   ```

5. **Open the dashboard in your browser:**
   Visit `http://127.0.0.1:8000`

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
uvicorn app:app --host 127.0.0.1 --port 8000
```
