import csv
import io
import os
from html import escape
from dotenv import load_dotenv
from typing import TypedDict, List
from uuid import uuid4
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph
from langchain_google_genai import ChatGoogleGenerativeAI
from PyPDF2 import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
import streamlit as st
from scoring import calculate_final_score, score_candidate

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="HireProAI",
    layout="wide"
)

# Dark professional styling
st.markdown("""
<style>
.stApp {
    background-color: #0f172a;
    color: #f1f5f9;
}
h1, h2, h3, h4 {
    color: #e2e8f0;
}
div[data-testid="stMetricValue"] {
    color: #38bdf8;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# LOAD API KEY
# -------------------------------------------------
load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    try:
        google_api_key = st.secrets["GOOGLE_API_KEY"]
    except (FileNotFoundError, KeyError):
        google_api_key = None

if not google_api_key:
    st.error("Set GOOGLE_API_KEY in your local .env file or Streamlit app secrets.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = google_api_key

# -------------------------------------------------
# LLM INIT
# -------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,
)

# -------------------------------------------------
# MODELS
# -------------------------------------------------
class ResumeData(BaseModel):
    name: str
    skills: List[str]
    experience_years: float = Field(ge=0)
    education: str


class JDData(BaseModel):
    required_skills: List[str]
    min_experience: float = Field(ge=0)
    role: str
    education_requirement: str


class InterviewQuestions(BaseModel):
    questions: List[str]


# -------------------------------------------------
# STATE
# -------------------------------------------------
class HiringState(TypedDict):
    resume_text: str
    jd_text: str
    resume_data: dict
    jd_data: dict
    match_result: dict
    interview_questions: dict


# -------------------------------------------------
# AGENTS
# -------------------------------------------------
def resume_parser(state: HiringState):
    structured_llm = llm.with_structured_output(ResumeData)
    result = structured_llm.invoke(
        f"Extract structured resume data from:\n{state['resume_text']}"
    )
    return {"resume_data": result.model_dump()}


def jd_analyzer(state: HiringState):
    structured_llm = llm.with_structured_output(JDData)
    result = structured_llm.invoke(
        "Extract structured job requirements from the job description below. "
        "Set education_requirement to the explicitly stated minimum education "
        "level, or an empty string if there is no explicit minimum. Do not infer "
        "an education requirement.\n"
        f"{state['jd_text']}"
    )
    return {"jd_data": result.model_dump()}


def matching_agent(state: HiringState):
    return {
        "match_result": score_candidate(state["resume_data"], state["jd_data"])
    }


def interview_agent(state: HiringState):
    structured_llm = llm.with_structured_output(InterviewQuestions)
    result = structured_llm.invoke(
        f"""
        Based on resume and job description,
        generate 5 personalized technical interview questions.
        Resume: {state['resume_data']}
        Job: {state['jd_data']}
        """
    )
    return {"interview_questions": result.model_dump()}


# -------------------------------------------------
# GRAPH
# -------------------------------------------------
builder = StateGraph(HiringState)

builder.add_node("resume_parser", resume_parser)
builder.add_node("jd_analyzer", jd_analyzer)
builder.add_node("matching_agent", matching_agent)
builder.add_node("interview_agent", interview_agent)

builder.set_entry_point("resume_parser")
builder.add_edge("resume_parser", "jd_analyzer")
builder.add_edge("jd_analyzer", "matching_agent")
builder.add_edge("matching_agent", "interview_agent")
builder.set_finish_point("interview_agent")

app_graph = builder.compile()

# -------------------------------------------------
# DETERMINISTIC SCORE
# -------------------------------------------------
def compute_final_score(candidate):
    return calculate_final_score(candidate["match_result"])


# -------------------------------------------------
# FILE TEXT EXTRACTION
# -------------------------------------------------
def extract_text_from_file(file):
    if file.type == "application/pdf":
        pdf = PdfReader(file)
        text = ""
        for page in pdf.pages:
            text += page.extract_text() or ""
        return text
    else:
        return file.read().decode("utf-8")


EXPORT_FIELDS = [
    "Candidate",
    "Source file",
    "Role",
    "Match score (%)",
    "Skill score (%)",
    "Experience score (%)",
    "Education score (%)",
    "Education score note",
    "Experience (years)",
    "Education",
    "Matched skills",
    "Missing skills",
]


def candidate_export_rows(candidates):
    rows = []
    for candidate in candidates:
        resume = candidate["resume_data"]
        match = candidate["match_result"]
        job = candidate["jd_data"]
        rows.append({
            "Candidate": resume["name"],
            "Source file": candidate.get("source_file", ""),
            "Role": job["role"],
            "Match score (%)": candidate["final_score"],
            "Skill score (%)": match["skill_match_score"],
            "Experience score (%)": match["experience_match_score"],
            "Education score (%)": match["education_match_score"],
            "Education score note": match["education_score_note"],
            "Experience (years)": resume["experience_years"],
            "Education": resume["education"],
            "Matched skills": ", ".join(match["matched_skills"]),
            "Missing skills": ", ".join(match["missing_skills"]),
        })
    return rows


def build_csv_export(candidates):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=EXPORT_FIELDS)
    writer.writeheader()
    writer.writerows(candidate_export_rows(candidates))
    return output.getvalue().encode("utf-8-sig")


def build_pdf_export(candidates):
    output = io.BytesIO()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#0f172a"),
    )
    heading_style = ParagraphStyle(
        "CandidateHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=8,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "CandidateDetails",
        parent=styles["BodyText"],
        spaceAfter=6,
        leading=14,
    )
    story = [
        Paragraph("HireProAI Candidate Results", title_style),
        Paragraph(f"{len(candidates)} candidates", styles["Normal"]),
        Spacer(1, 16),
    ]

    for row in candidate_export_rows(candidates):
        story.append(Paragraph(
            f"{escape(str(row['Candidate']))} - {row['Match score (%)']}%",
            heading_style,
        ))
        for field in EXPORT_FIELDS[1:]:
            value = escape(str(row[field])).replace("\n", "<br/>") or "-"
            story.append(Paragraph(f"<b>{escape(field)}:</b> {value}", body_style))
        story.append(Spacer(1, 10))

    document = SimpleDocTemplate(
        output,
        pagesize=letter,
        rightMargin=42,
        leftMargin=42,
        topMargin=42,
        bottomMargin=42,
        title="HireProAI Candidate Results",
    )
    document.build(story)
    return output.getvalue()


def get_cached_summary(candidate, key, prompt):
    summaries = candidate.setdefault("summaries", {})
    if key not in summaries:
        summaries[key] = llm.invoke(prompt).content
    return summaries[key]


# -------------------------------------------------
# UI
# -------------------------------------------------
st.title("🏢✨ HireProAI — AI Hiring Intelligence Platform")

uploaded_files = st.file_uploader(
    "Upload Resume Files (PDF or TXT)",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

jd_text = st.text_area("Job Description", height=200)

if "ranked_candidates" not in st.session_state:
    st.session_state.ranked_candidates = None

# -------------------------------------------------
# EVALUATE BUTTON
# -------------------------------------------------
if st.button("Evaluate Candidates 🚀"):

    if not uploaded_files:
        st.warning("Please upload at least one resume.")
        st.stop()

    results = []

    for file in uploaded_files:
        resume_text = extract_text_from_file(file)

        state = {
            "resume_text": resume_text,
            "jd_text": jd_text,
            "resume_data": {},
            "jd_data": {},
            "match_result": {},
            "interview_questions": {}
        }

        output = app_graph.invoke(state)
        output["final_score"] = compute_final_score(output)
        output["candidate_id"] = uuid4().hex
        output["source_file"] = file.name
        results.append(output)

    ranked_candidates = sorted(
        results,
        key=lambda x: (
            x["final_score"],
            len(x["match_result"]["matched_skills"]),
            x["resume_data"]["experience_years"]
        ),
        reverse=True
    )

    st.session_state.ranked_candidates = ranked_candidates


# -------------------------------------------------
# DISPLAY RESULTS
# -------------------------------------------------
if st.session_state.ranked_candidates:

    ranked_candidates = st.session_state.ranked_candidates

    st.subheader("🏆 Candidate Ranking Dashboard")

    filter_columns = st.columns([1.3, 1, 1.5])
    with filter_columns[0]:
        candidate_search = st.text_input("Search name or source file")
    with filter_columns[1]:
        minimum_score = st.slider("Minimum match score", 0, 100, 0)
    available_skills = sorted({
        skill
        for candidate in ranked_candidates
        for skill in candidate["match_result"]["matched_skills"]
    }, key=str.casefold)
    with filter_columns[2]:
        selected_skills = st.multiselect(
            "Filter by matched skills (any)",
            options=available_skills,
        )

    search_term = candidate_search.casefold().strip()
    selected_skill_set = {skill.casefold() for skill in selected_skills}
    filtered_candidates = [
        candidate
        for candidate in ranked_candidates
        if candidate["final_score"] >= minimum_score
        and (
            not search_term
            or search_term in candidate["resume_data"]["name"].casefold()
            or search_term in candidate.get("source_file", "").casefold()
        )
        and (
            not selected_skill_set
            or selected_skill_set.intersection(
                skill.casefold()
                for skill in candidate["match_result"]["matched_skills"]
            )
        )
    ]
    st.caption(
        f"Showing {len(filtered_candidates)} of {len(ranked_candidates)} candidates. "
        "Downloads include only candidates matching these filters."
    )

    if not filtered_candidates:
        st.info("No candidates match the selected filters.")
    else:
        csv_data = build_csv_export(filtered_candidates)
        pdf_data = build_pdf_export(filtered_candidates)
        download_columns = st.columns(2)
        with download_columns[0]:
            st.download_button(
                "Download filtered results (CSV)",
                data=csv_data,
                file_name="hireproai_candidates.csv",
                mime="text/csv",
                width="stretch",
            )
        with download_columns[1]:
            st.download_button(
                "Download filtered results (PDF)",
                data=pdf_data,
                file_name="hireproai_candidates.pdf",
                mime="application/pdf",
                width="stretch",
            )

        for candidate in ranked_candidates:
            candidate.setdefault("candidate_id", uuid4().hex)
            candidate.setdefault("source_file", "")
        candidates_by_id = {
            candidate["candidate_id"]: candidate
            for candidate in filtered_candidates
        }
        compare_key = "compare_candidate_ids"
        if compare_key in st.session_state:
            st.session_state[compare_key] = [
                candidate_id
                for candidate_id in st.session_state[compare_key]
                if candidate_id in candidates_by_id
            ]
        selected_candidate_ids = st.multiselect(
            "Compare candidates (select up to 3)",
            options=list(candidates_by_id),
            format_func=lambda candidate_id: (
                f"{candidates_by_id[candidate_id]['resume_data']['name']} "
                f"({candidates_by_id[candidate_id].get('source_file', '')})"
            ),
            max_selections=3,
            key=compare_key,
        )
        if selected_candidate_ids:
            st.subheader("Candidate comparison")
            comparison_rows = []
            for candidate_id in selected_candidate_ids:
                candidate = candidates_by_id[candidate_id]
                resume = candidate["resume_data"]
                match = candidate["match_result"]
                comparison_rows.append({
                    "Candidate": resume["name"],
                    "Source file": candidate.get("source_file", ""),
                    "Match score (%)": candidate["final_score"],
                    "Skill score (%)": match["skill_match_score"],
                    "Experience score (%)": match["experience_match_score"],
                    "Education score (%)": match["education_match_score"],
                    "Education score note": match["education_score_note"],
                    "Experience (years)": resume["experience_years"],
                    "Education": resume["education"],
                    "Matched skills": ", ".join(match["matched_skills"]),
                    "Missing skills": ", ".join(match["missing_skills"]),
                })
            st.dataframe(comparison_rows, hide_index=True, width="stretch")

        st.markdown("---")
        for i, candidate in enumerate(filtered_candidates, 1):
            name = candidate["resume_data"]["name"]
            score = candidate["final_score"]
            matched = candidate["match_result"]["matched_skills"]
            missing = candidate["match_result"]["missing_skills"]

            title = f"🥇 Rank {i}: {name}" if i == 1 else f"Rank {i}: {name}"
            st.markdown(f"### {title}")
            st.metric("Selection Match Percentage", f"{score}%")
            st.caption(
                f"Score breakdown — Skills: {candidate['match_result']['skill_match_score']}% "
                f"(60%), Experience: {candidate['match_result']['experience_match_score']}% "
                f"(30%), Education: {candidate['match_result']['education_match_score']}% "
                f"(10%). {candidate['match_result']['education_score_note']}"
            )
            st.write("**Matched Skills:**", ", ".join(matched))
            st.write("**Missing Skills:**", ", ".join(missing))

            summary = get_cached_summary(
                candidate,
                "strength",
                "Give 3 concise bullet points explaining what is impressive "
                f"about this candidate for the role.\nCandidate:{candidate}",
            )
            st.write("**Why This Candidate Stands Out:**")
            st.write(summary)
            st.markdown("---")

        top_candidate = filtered_candidates[0]
        st.subheader("📌 Selected Candidate Summary")
        st.success(
            f"{top_candidate['resume_data']['name']} selected with "
            f"{top_candidate['final_score']}% match"
        )
        abilities_summary = get_cached_summary(
            top_candidate,
            "role_fit",
            "Explain in a professional short paragraph why this candidate "
            f"is ideal for the role.\nCandidate:{top_candidate}",
        )
        st.write(abilities_summary)

        st.subheader("💬 Interview Questions Plan")
        with st.expander("Click to View AI-Generated Interview Questions"):
            for idx, question in enumerate(
                top_candidate["interview_questions"]["questions"],
                1,
            ):
                st.write(f"{idx}. {question}")