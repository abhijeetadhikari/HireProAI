# 🏢 HireProAI — AI Hiring Intelligence Platform

A recruiter decision-support app built with **Google Gemini 2.5 Flash** and **Streamlit**. HireProAI extracts resume and job details, supports human review, and calculates advisory candidate scores.

---

## 🚀 Features

- 📄 **Resume Parser** — Extracts structured data (Skills, Experience, Education) from PDF/TXT/DOCX files using a four-worker pool for concurrent job-description and resume extraction. Parsed data is cached in memory by file SHA-256 and model (up to 128 entries) to avoid repeat Gemini calls. Empty or suspicious extraction is flagged for manual review; scanned PDFs require OCR.
- 🎯 **JD Analyzer** — Breaks down job descriptions into required skills and minimum experience.
- ⚖️ **Deterministic Scorer** — Calculates a weighted score: 60% skills + 30% experience + 10% education. Skill matching recognizes common aliases such as React/React.js and JS/JavaScript. Resume text evidence can be suggested during review, but only reviewer-confirmed suggestions affect skill scores. Experience points scale to the stated minimum and cap at 100% (100 if no minimum is stated); education points are awarded only when an explicitly required degree level is recognized and met. With no explicit education requirement, education contributes 0. The score breakdown and education explanation appear in the UI and downloads.
- 👥 **Human Review** — Review and edit extracted job criteria and candidate details before scoring. Skill results show matching resume excerpts when found; a required skill not found in the text is not proof that a candidate lacks it.
- 📝 **Recruiter Decision Log** — Record Shortlist, Hold, or Pass for each candidate with a required note. Decisions and notes appear in CSV/PDF reports; scores remain advisory.
- ⚠️ **Advisory Only** — Rankings are not hiring decisions and must not be used for automatic rejection or as the sole basis for hiring. This project has not undergone a fairness evaluation; validate it with appropriately governed data before relying on its scores.
- 💡 **AI Insights** — Generates 3 concise bullet points explaining why a candidate stands out.
- 💬 **Interview Architect** — Crafts 5 tailored technical questions based on the candidate's background.
- 📊 **Candidate Reports** — Filter and compare candidates, then download results as CSV or PDF.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| [Streamlit](https://streamlit.io/) | Web UI & Dashboard |
| [Google Gemini 2.5 Flash](https://ai.google.dev/) | LLM powering extraction and reasoning |
| [Pydantic](https://docs.pydantic.dev/) | Structured data validation |
| [pdfplumber](https://github.com/jsvine/pdfplumber) | Layout-aware PDF text extraction |
| [python-docx](https://python-docx.readthedocs.io/) | DOCX text extraction |
| [ReportLab](https://www.reportlab.com/) | PDF report generation |

---

## 🧠 Agent Pipeline

The system extracts details, pauses for recruiter review, then scores locally. AI-generated strengths, role-fit summaries, and interview questions are generated only when a recruiter requests them:

[Resume & JD Input]
│
▼
[Resume Parser + JD Analyzer] ──► Structured Data for Human Review
│
▼
[Recruiter Reviews / Corrects Details]
│
▼
[Deterministic Scorer] ──► Advisory Score + Skill Evidence
│
▼
[Optional AI insights / interview questions] ──► Generated on demand


---

## 📁 Project Structure

HireProAI/
│
├── app.py               # Streamlit UI and session state
├── pipeline.py          # LLM extraction and on-demand generation
├── extract.py           # PDF, DOCX, and TXT text extraction
├── scoring.py           # Deterministic candidate scoring
├── exports.py           # CSV and PDF report generation
├── storage.py           # SQLite saved-run and decision persistence
├── requirements.txt     # Python dependencies
├── tests/               # Scoring and UI tests
└── outputs/             # Application screenshots

## 🔐 API Key Setup

For local development, set `GOOGLE_API_KEY` in a `.env` file in the project root. For Streamlit Community Cloud, add `GOOGLE_API_KEY = "your-key"` under the app's **Settings → Secrets**. Do not commit `.env` or your API key.

## 💾 Saved Runs

Scored runs are saved automatically to `hireproai.sqlite3`. The latest run is restored when the app starts, and earlier runs can be loaded from the **Saved runs** sidebar. The database contains job descriptions, resume text, reviewed candidate fields, scores, and recruiter decisions; protect it as sensitive hiring data. Set `HIREPROAI_DB_PATH` to use another location. Hosted deployments need persistent disk storage for runs to survive restarts. The app has no per-user access control, so keep shared deployments private until authentication and run-level authorization are added.

---

## 📸 Outputs

### 1. Dashboard & File Upload
<img src="outputs/1.jpeg" alt="Dashboard" width="800"/>

### 2. Candidate Ranking & Insights
<img src="outputs/2.jpeg" alt="Ranking" width="800"/>

### 3. Interview Plan & Summary
<img src="outputs/3.jpeg" alt="Interview Plan" width="800"/>

---

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).