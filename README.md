# 🏢 HireProAI — AI Hiring Intelligence Platform

A sophisticated multi-agent recruitment pipeline built with **LangGraph**, **Google Gemini 2.5 Flash**, and **Streamlit**. **HireProAI** automates talent acquisition by parsing resumes, analyzing job descriptions, and generating personalized interview strategies.

---

## 🚀 Features

- 📄 **Resume Parser** — Extracts structured data (Skills, Experience, Education) from PDF/TXT files.
- 🎯 **JD Analyzer** — Breaks down job descriptions into required skills and minimum experience.
- ⚖️ **Deterministic Scorer** — Calculates a weighted score: 60% skills + 30% experience + 10% education. Skill points use exact case-insensitive matches against required skills (0 if none are listed); experience points scale to the stated minimum and cap at 100% (100 if no minimum is stated); education points are awarded only when an explicitly required degree level is recognized and met. With no explicit education requirement, education contributes 0. The score breakdown and education explanation appear in the UI and downloads.
- 👥 **Human Review** — Review and edit extracted job criteria and candidate details before scoring. Skill results show matching resume excerpts when found; a required skill not found in the text is not proof that a candidate lacks it.
- ⚠️ **Advisory Only** — Rankings are not hiring decisions and must not be used for automatic rejection or as the sole basis for hiring. This project has not undergone a fairness evaluation; validate it with appropriately governed data before relying on its scores.
- 💡 **AI Insights** — Generates 3 concise bullet points explaining why a candidate stands out.
- 💬 **Interview Architect** — Crafts 5 tailored technical questions based on the candidate's background.
- 📊 **Candidate Reports** — Filter and compare candidates, then download results as CSV or PDF.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| [Streamlit](https://streamlit.io/) | Web UI & Dashboard |
| [LangGraph](https://github.com/langchain-ai/langgraph) | Multi-agent state machine orchestration |
| [Google Gemini 2.5 Flash](https://ai.google.dev/) | LLM powering extraction and reasoning |
| [Pydantic](https://docs.pydantic.dev/) | Structured data validation |
| [PyPDF2](https://pypdf2.readthedocs.io/) | PDF text extraction engine |
| [ReportLab](https://www.reportlab.com/) | PDF report generation |

---

## 🧠 Agent Pipeline

The system extracts details, pauses for recruiter review, and then runs a **StateGraph** for scoring and interview planning:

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
[Interview Agent] ──► Generates 5 Custom Questions


---

## 📁 Project Structure

HireProAI/
│
├── app.py               # Main application & LangGraph logic
├── requirements.txt     # Python dependencies
└── outputs/             # Application screenshots
├── 1.jpeg

├── 2.jpeg

└── 3.jpeg

## 🔐 API Key Setup

For local development, set `GOOGLE_API_KEY` in a `.env` file in the project root. For Streamlit Community Cloud, add `GOOGLE_API_KEY = "your-key"` under the app's **Settings → Secrets**. Do not commit `.env` or your API key.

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