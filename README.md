# Intra-PDF Question Dependency Detector

AI-based tool to upload one question-paper PDF and detect questions that may give clues for solving other questions in the same paper.

The project uses only the uploaded question-paper PDF at runtime. It does **not** require teacher-confirmed JSON files, hard-coded question numbers, or a separate verified PDF.

## Default workflow

```text
Upload question-paper PDF
→ extract questions
→ generate same-paper candidate pairs
→ keep high-probability clue/dependency matches
→ verify matches with Gemini by confidence
→ show brief matched locations and matched parts
→ generate brief Excel, JSON, and PDF reports
```

## Default settings

```text
Embedding backend: sentence-transformers
Precision mode: high
Gemini review: enabled
Provider: gemini
Model: gemini-2.5-pro
Confidence threshold: 0.80
Review limit: 999
Heuristic fallback: disabled
```

These defaults are controlled from `.env` / `app/config.py`, not from the frontend.

## Install

```powershell
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and set your Gemini key:

```env
GEMINI_API_KEY=your_real_gemini_key_here
```

## Run frontend

```powershell
python run_web_app.py
```

Open:

```text
http://127.0.0.1:8000
```

The frontend has only:

```text
Upload question-paper PDF
Analyze PDF
Results
Download reports
```

All model, precision, threshold, and Gemini settings are handled by the backend defaults.

## Run CLI

```powershell
python run_intra_pdf_detector.py data/input/neet.pdf
```

Offline run without Gemini:

```powershell
python run_intra_pdf_detector.py data/input/neet.pdf --no-llm
```

## Reports

Generated reports are saved in:

```text
data/output/
```

Frontend upload reports are saved in:

```text
data/output/web_runs/<run_id>/
```

Report output is intentionally brief for faculty review. It shows:

```text
Question pair
Matched location (for example Q8 option (3) ↔ Q12 option (4))
Matched part
Score
Gemini verification
```

It does not print long question explanations in the frontend table.

## Gemini connection test

```powershell
python check_gemini_connection.py
```

## Tests

```powershell
python -m pytest -q
```

## Deploy on Render

1. Push this project to GitHub.
2. Create a new Render Web Service from the GitHub repository.
3. Use the included `render.yaml`, or set manually:

```text
Build command: pip install -r requirements.txt
Start command: uvicorn app.web_server:api --host 0.0.0.0 --port $PORT
```

4. Add your secret environment variable in Render:

```env
GEMINI_API_KEY=your_real_gemini_key_here
```

Do not upload `.env` to GitHub.
