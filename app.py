import csv
import io
import os
import re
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
from scoring import calculate_final_score, find_skill_evidence, score_candidate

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
# REVIEWED CANDIDATE GRAPH
# -------------------------------------------------
builder = StateGraph(HiringState)

builder.add_node("matching_agent", matching_agent)
builder.add_node("interview_agent", interview_agent)

builder.set_entry_point("matching_agent")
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
    "Decision status",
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
            "Decision status": "Advisory only; human review required",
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
st.warning(
    "Decision support only: review the source evidence and corrected details "
    "before using a score. Do not use scores for automatic rejection or as the "
    "sole basis for hiring. This project has not undergone a fairness evaluation; "
    "validate it for bias with appropriately governed data before relying on scores."
)

if "ranked_candidates" not in st.session_state:
    st.session_state.ranked_candidates = None
if "pending_review" not in st.session_state:
    st.session_state.pending_review = None

uploaded_files = st.file_uploader(
    "Upload Resume Files (PDF or TXT)",
    type=["pdf", "txt"],
    accept_multiple_files=True,
    disabled=bool(st.session_state.pending_review),
)

jd_text = st.text_area(
    "Job Description",
    height=200,
    disabled=bool(st.session_state.pending_review),
)

# -------------------------------------------------
# EXTRACT FOR HUMAN REVIEW
# -------------------------------------------------
if st.button(
    "Extract details for review",
    disabled=bool(st.session_state.pending_review),
):
    if not uploaded_files:
        st.warning("Please upload at least one resume.")
    elif not jd_text.strip():
        st.warning("Enter a job description before extracting candidate details.")
    else:
        jd_state = {
            "resume_text": "",
            "jd_text": jd_text,
            "resume_data": {},
            "jd_data": {},
            "match_result": {},
            "interview_questions": {},
        }
        extracted_jd = jd_analyzer(jd_state)["jd_data"]
        pending_candidates = []

        for file in uploaded_files:
            resume_text = extract_text_from_file(file)
            resume_state = {
                **jd_state,
                "resume_text": resume_text,
            }
            extracted_resume = resume_parser(resume_state)["resume_data"]
            candidate_id = uuid4().hex
            pending_candidates.append({
                "candidate_id": candidate_id,
                "source_file": file.name,
                "resume_text": resume_text,
                "resume_data": extracted_resume,
            })
            st.session_state[f"review_name_{candidate_id}"] = extracted_resume["name"]
            st.session_state[f"review_skills_{candidate_id}"] = "\n".join(
                extracted_resume["skills"]
            )
            st.session_state[f"review_experience_{candidate_id}"] = float(
                extracted_resume["experience_years"]
            )
            st.session_state[f"review_education_{candidate_id}"] = extracted_resume["education"]

        st.session_state.pending_review = {
            "candidates": pending_candidates,
            "jd_data": extracted_jd,
        }
        st.session_state.ranked_candidates = None
        st.session_state.review_role = extracted_jd["role"]
        st.session_state.review_required_skills = "\n".join(
            extracted_jd["required_skills"]
        )
        st.session_state.review_min_experience = float(extracted_jd["min_experience"])
        st.session_state.review_education_requirement = extracted_jd["education_requirement"]
        st.session_state.review_acknowledgement = False


if st.session_state.pending_review:
    st.subheader("Review extracted details")
    st.caption(
        "Check each profile against its uploaded resume. You can edit the "
        "extracted fields and job criteria below; scores are calculated only "
        "after you confirm this review."
    )

    if st.button("Discard review and start over"):
        st.session_state.pending_review = None
        st.session_state.ranked_candidates = None
        st.rerun()

    pending = st.session_state.pending_review
    for candidate in pending["candidates"]:
        with st.expander(f"Original resume — {candidate['source_file']}"):
            st.text(candidate["resume_text"])

    with st.form("human_review"):
        st.markdown("#### Job criteria")
        role = st.text_input("Role", key="review_role")
        required_skills_text = st.text_area(
            "Required skills (one per line)",
            key="review_required_skills",
        )
        min_experience = st.number_input(
            "Minimum experience (years)",
            min_value=0.0,
            step=0.5,
            key="review_min_experience",
        )
        education_requirement = st.text_input(
            "Explicit minimum education requirement (leave blank if none)",
            key="review_education_requirement",
        )

        st.markdown("#### Candidate details")
        for index, candidate in enumerate(pending["candidates"], 1):
            candidate_id = candidate["candidate_id"]
            st.markdown(f"**{index}. {candidate['source_file']}**")
            st.text_input(
                "Candidate name",
                key=f"review_name_{candidate_id}",
            )
            st.text_area(
                "Extracted skills (one per line)",
                key=f"review_skills_{candidate_id}",
            )
            st.number_input(
                "Experience (years)",
                min_value=0.0,
                step=0.5,
                key=f"review_experience_{candidate_id}",
            )
            st.text_input(
                "Education",
                key=f"review_education_{candidate_id}",
            )

        review_acknowledged = st.checkbox(
            "I reviewed the source resumes and job criteria, and understand "
            "that scores are advisory only.",
            key="review_acknowledgement",
        )
        submitted = st.form_submit_button("Confirm review and calculate advisory scores")

    if submitted:
        if not review_acknowledged:
            st.error("Review and acknowledge the source details before calculating scores.")
        elif not role.strip():
            st.error("Enter the role before calculating advisory scores.")
        elif any(
            not st.session_state[
                f"review_name_{candidate['candidate_id']}"
            ].strip()
            for candidate in pending["candidates"]
        ):
            st.error("Each candidate must have a name before calculating scores.")
        else:
            reviewed_jd = {
                "role": role.strip(),
                "required_skills": list(dict.fromkeys(
                    skill.strip()
                    for skill in re.split(r"[\n,]", required_skills_text)
                    if skill.strip()
                )),
                "min_experience": min_experience,
                "education_requirement": education_requirement.strip(),
            }
            results = []
            with st.spinner("Calculating advisory scores and interview questions..."):
                for candidate in pending["candidates"]:
                    candidate_id = candidate["candidate_id"]
                    reviewed_resume = {
                        "name": st.session_state[f"review_name_{candidate_id}"].strip(),
                        "skills": list(dict.fromkeys(
                            skill.strip()
                            for skill in re.split(
                                r"[\n,]",
                                st.session_state[f"review_skills_{candidate_id}"],
                            )
                            if skill.strip()
                        )),
                        "experience_years": st.session_state[
                            f"review_experience_{candidate_id}"
                        ],
                        "education": st.session_state[
                            f"review_education_{candidate_id}"
                        ].strip(),
                    }
                    state = {
                        "resume_text": candidate["resume_text"],
                        "jd_text": jd_text,
                        "resume_data": reviewed_resume,
                        "jd_data": reviewed_jd,
                        "match_result": {},
                        "interview_questions": {},
                    }
                    output = app_graph.invoke(state)
                    output["final_score"] = compute_final_score(output)
                    output["candidate_id"] = candidate_id
                    output["source_file"] = candidate["source_file"]
                    results.append(output)

            st.session_state.ranked_candidates = sorted(
                results,
                key=lambda candidate: (
                    candidate["final_score"],
                    len(candidate["match_result"]["matched_skills"]),
                    candidate["resume_data"]["experience_years"],
                ),
                reverse=True,
            )
            st.session_state.pending_review = None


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
        "Downloads include only candidates matching these filters. Filters do not "
        "make hiring decisions."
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
                    "Decision status": "Advisory only; human review required",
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
            st.metric("Advisory Match Score", f"{score}%")
            st.caption(
                f"Score breakdown — Skills: {candidate['match_result']['skill_match_score']}% "
                f"(60%), Experience: {candidate['match_result']['experience_match_score']}% "
                f"(30%), Education: {candidate['match_result']['education_match_score']}% "
                f"(10%). {candidate['match_result']['education_score_note']}"
            )
            st.write("**Matched Skills:**", ", ".join(matched))
            st.write("**Missing Skills:**", ", ".join(missing))
            with st.expander("Skill evidence from the uploaded resume"):
                for skill in candidate["jd_data"]["required_skills"]:
                    evidence = find_skill_evidence(candidate["resume_text"], skill)
                    if skill in matched:
                        st.markdown(f"**Matched: {skill}**")
                        if evidence:
                            st.code(evidence)
                        else:
                            st.caption(
                                "No exact quote found in the source text; manually verify "
                                "the extracted skill."
                            )
                    else:
                        st.markdown(f"**Not matched: {skill}**")
                        if evidence:
                            st.caption(
                                "The source contains this wording, but the reviewed "
                                "skill list did not match it. Check the extraction."
                            )
                            st.code(evidence)
                        else:
                            st.caption(
                                "No exact wording was found. This does not prove the "
                                "candidate lacks the skill."
                            )

            summary = get_cached_summary(
                candidate,
                "strength",
                "Give 3 concise, role-relevant strengths for human review. Use only "
                "the reviewed structured candidate and job details. Do not recommend "
                f"selection.\nCandidate:{candidate}",
            )
            st.write("**AI-generated strengths for human review:**")
            st.write(summary)
            st.markdown("---")

        top_candidate = filtered_candidates[0]
        st.subheader("📌 Candidate role-fit summary")
        st.info(
            f"{top_candidate['resume_data']['name']} has the highest advisory score "
            f"({top_candidate['final_score']}%). This is not a hiring decision."
        )
        abilities_summary = get_cached_summary(
            top_candidate,
            "role_fit",
            "Summarize the reviewed candidate's role-relevant strengths and gaps "
            "for human review. Do not describe the candidate as ideal or recommend "
            f"selection.\nCandidate:{top_candidate}",
        )
        st.write(abilities_summary)

        st.subheader("💬 Interview Questions Plan")
        with st.expander("Click to View AI-Generated Interview Questions"):
            for idx, question in enumerate(
                top_candidate["interview_questions"]["questions"],
                1,
            ):
                st.write(f"{idx}. {question}")