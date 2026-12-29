import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from uuid import uuid4
import streamlit as st
from extract import process_uploaded_resume, split_processed_resumes
from exports import build_csv_export, build_pdf_export
from pipeline import HiringPipeline
from scoring import (
    calculate_final_score,
    find_skill_evidence,
    score_candidate,
    skills_equivalent,
)
import storage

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

# -------------------------------------------------
# PIPELINE RESOURCE
# -------------------------------------------------
@st.cache_resource
def get_pipeline(api_key: str) -> HiringPipeline:
    return HiringPipeline(api_key)


pipeline = get_pipeline(google_api_key)
MAX_CONCURRENT_EXTRACTIONS = 4
storage.initialize_database()


def get_cached_summary(candidate, key, prompt):
    summaries = candidate.setdefault("summaries", {})
    if key not in summaries:
        summaries[key] = pipeline.generate_summary(prompt)
    return summaries[key]


def process_resume_file(file_info):
    return process_uploaded_resume(
        file_info,
        pipeline.extract_resume_for_file,
    )


def parse_skill_text(value):
    skills = []
    for item in re.split(r"[\n,]", value):
        skill = item.strip()
        if skill and not any(
            skills_equivalent(skill, existing_skill)
            for existing_skill in skills
        ):
            skills.append(skill)
    return skills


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
    latest_run = storage.load_latest_run()
    st.session_state.ranked_candidates = (
        latest_run["candidates"] if latest_run else None
    )
    st.session_state.active_run_id = latest_run["run_id"] if latest_run else None
    st.session_state.active_jd_text = latest_run["jd_text"] if latest_run else ""
if "pending_review" not in st.session_state:
    st.session_state.pending_review = None
if "active_run_id" not in st.session_state:
    st.session_state.active_run_id = None
if "active_jd_text" not in st.session_state:
    st.session_state.active_jd_text = ""
if "saved_run_selector_next" in st.session_state:
    st.session_state.saved_run_selector = st.session_state.pop(
        "saved_run_selector_next"
    )
elif (
    "saved_run_selector" not in st.session_state
    and st.session_state.active_run_id
):
    st.session_state.saved_run_selector = st.session_state.active_run_id
if "decision_saved_message" in st.session_state:
    st.success(st.session_state.pop("decision_saved_message"))

saved_runs = storage.list_saved_runs()
if saved_runs:
    saved_runs_by_id = {run["run_id"]: run for run in saved_runs}
    with st.sidebar:
        st.subheader("Saved runs")
        selected_run_id = st.selectbox(
            "Load a saved run",
            options=list(saved_runs_by_id),
            format_func=lambda run_id: (
                f"{saved_runs_by_id[run_id]['role']} — "
                f"{saved_runs_by_id[run_id]['created_at']} "
                f"({saved_runs_by_id[run_id]['candidate_count']} candidates)"
            ),
            key="saved_run_selector",
        )
        if st.button("Load selected run"):
            saved_run = storage.load_saved_run(selected_run_id)
            st.session_state.ranked_candidates = saved_run["candidates"]
            st.session_state.active_run_id = saved_run["run_id"]
            st.session_state.active_jd_text = saved_run["jd_text"]
            st.session_state.pending_review = None
            st.session_state.compare_candidate_ids = []
            st.rerun()

uploaded_files = st.file_uploader(
    "Upload Resume Files (PDF, TXT, or DOCX)",
    type=["pdf", "txt", "docx"],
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
        file_info_list = []
        for file in uploaded_files:
            file_content = file.getvalue()
            file_info_list.append({
                "candidate_id": uuid4().hex,
                "file_name": file.name,
                "content": file_content,
                "file_hash": hashlib.sha256(file_content).hexdigest(),
            })

        progress = st.progress(0, text=f"Parsed 0 of {len(file_info_list)} resumes")
        progress_details = st.empty()
        completed_file_names = []
        extracted_jd = None
        jd_error = None
        pending_candidates_by_index = [None] * len(file_info_list)

        with ThreadPoolExecutor(
            max_workers=min(
                MAX_CONCURRENT_EXTRACTIONS,
                len(file_info_list) + 1,
            )
        ) as executor:
            jd_future = executor.submit(pipeline.analyze_job_description, jd_text)
            resume_futures = {
                executor.submit(process_resume_file, file_info): (index, file_info)
                for index, file_info in enumerate(file_info_list)
            }

            completed_resumes = 0
            for future in as_completed([jd_future, *resume_futures]):
                if future is jd_future:
                    try:
                        extracted_jd = future.result()
                    except Exception as error:
                        jd_error = error
                        st.error(
                            f"Could not analyze the job description: {error}"
                        )
                    else:
                        progress_details.text(
                            f"Job description analyzed. Parsed {completed_resumes} of "
                            f"{len(file_info_list)} resumes."
                        )
                    continue

                index, file_info = resume_futures[future]
                candidate = future.result()
                pending_candidates_by_index[index] = candidate
                completed_resumes += 1
                completed_file_names.append(file_info["file_name"])
                progress.progress(
                    completed_resumes / len(file_info_list),
                    text=(
                        f"Parsed {completed_resumes} of "
                        f"{len(file_info_list)} resumes"
                    ),
                )
                progress_details.text(
                    "Completed: " + ", ".join(completed_file_names)
                )

        pending_candidates, extraction_failures = split_processed_resumes(
            pending_candidates_by_index
        )
        if jd_error is not None:
            st.stop()
        if not pending_candidates:
            st.error(
                "No resumes could be processed. Fix the files below and try again."
            )
            for failure in extraction_failures:
                st.error(
                    f"{failure['source_file']}: {failure['extraction_error']}"
                )
            st.stop()

        for candidate in pending_candidates:
            extracted_resume = candidate["resume_data"]
            candidate_id = candidate["candidate_id"]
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
            "extraction_failures": extraction_failures,
        }
        st.session_state.ranked_candidates = None
        st.session_state.active_run_id = None
        st.session_state.active_jd_text = jd_text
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
        st.session_state.active_run_id = None
        st.rerun()

    pending = st.session_state.pending_review
    for failure in pending.get("extraction_failures", []):
        st.error(
            f"Skipped {failure['source_file']}: {failure['extraction_error']}"
        )
    for candidate in pending["candidates"]:
        with st.expander(f"Original resume — {candidate['source_file']}"):
            st.text(candidate["resume_text"])
        if candidate.get("extraction_warning"):
            st.warning(
                f"{candidate['extraction_warning']} AI extraction was skipped "
                "for this file."
            )
            st.text(f"File flagged: {candidate['source_file']}")

    with st.form("human_review"):
        st.markdown("#### Job criteria")
        role = st.text_input("Role", key="review_role")
        required_skills_text = st.text_area(
            "Required skills (one per line)",
            key="review_required_skills",
        )
        review_required_skills = parse_skill_text(required_skills_text)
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
        skill_suggestions = {}
        for index, candidate in enumerate(pending["candidates"], 1):
            candidate_id = candidate["candidate_id"]
            st.markdown(f"**{index}. {candidate['source_file']}**")
            st.text_input(
                "Candidate name",
                key=f"review_name_{candidate_id}",
            )
            candidate_skills_text = st.text_area(
                "Extracted skills (one per line)",
                key=f"review_skills_{candidate_id}",
            )
            current_candidate_skills = parse_skill_text(candidate_skills_text)
            candidate_suggestions = []
            for skill_index, required_skill in enumerate(review_required_skills):
                if any(
                    skills_equivalent(required_skill, candidate_skill)
                    for candidate_skill in current_candidate_skills
                ):
                    continue
                evidence = find_skill_evidence(
                    candidate["resume_text"],
                    required_skill,
                )
                if evidence is None:
                    continue

                suggestion_key = (
                    f"review_skill_suggestion_{candidate_id}_"
                    f"{skill_index}_{required_skill}"
                )
                st.caption(
                    f"Possible evidence for {required_skill}; confirm it if correct. "
                    "It affects the score only after you confirm."
                )
                st.code(evidence)
                st.checkbox(
                    f"Confirm {required_skill} from the resume",
                    key=suggestion_key,
                )
                candidate_suggestions.append((required_skill, suggestion_key))
            skill_suggestions[candidate_id] = candidate_suggestions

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
            if candidate.get("extraction_warning"):
                st.checkbox(
                    "I checked the original file and manually verified or corrected "
                    "these candidate details.",
                    key=f"review_extraction_ack_{candidate_id}",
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
        elif any(
            candidate.get("extraction_warning")
            and not st.session_state.get(
                f"review_extraction_ack_{candidate['candidate_id']}",
                False,
            )
            for candidate in pending["candidates"]
        ):
            st.error(
                "Manually verify and confirm the candidate details for each file "
                "with an extraction warning before scoring."
            )
        elif any(
            candidate.get("extraction_warning")
            and not parse_skill_text(
                st.session_state[f"review_skills_{candidate['candidate_id']}"]
            )
            and not any(
                st.session_state.get(suggestion_key, False)
                for _, suggestion_key in skill_suggestions[candidate["candidate_id"]]
            )
            and float(
                st.session_state[f"review_experience_{candidate['candidate_id']}"]
            ) <= 0
            and not st.session_state[
                f"review_education_{candidate['candidate_id']}"
            ].strip()
            for candidate in pending["candidates"]
        ):
            st.error(
                "Add reviewed skills, experience, or education for each file with "
                "an extraction warning before scoring."
            )
        else:
            reviewed_jd = {
                "role": role.strip(),
                "required_skills": review_required_skills,
                "min_experience": min_experience,
                "education_requirement": education_requirement.strip(),
            }
            results = []
            with st.spinner("Calculating advisory scores..."):
                for candidate in pending["candidates"]:
                    candidate_id = candidate["candidate_id"]
                    reviewed_skills = parse_skill_text(
                        st.session_state[f"review_skills_{candidate_id}"]
                    )
                    for suggested_skill, suggestion_key in skill_suggestions[
                        candidate_id
                    ]:
                        if st.session_state.get(suggestion_key, False) and not any(
                            skills_equivalent(suggested_skill, skill)
                            for skill in reviewed_skills
                        ):
                            reviewed_skills.append(suggested_skill)
                    reviewed_resume = {
                        "name": st.session_state[f"review_name_{candidate_id}"].strip(),
                        "skills": reviewed_skills,
                        "experience_years": st.session_state[
                            f"review_experience_{candidate_id}"
                        ],
                        "education": st.session_state[
                            f"review_education_{candidate_id}"
                        ].strip(),
                    }
                    match_result = score_candidate(reviewed_resume, reviewed_jd)
                    results.append({
                        "resume_text": candidate["resume_text"],
                        "resume_data": reviewed_resume,
                        "jd_data": reviewed_jd,
                        "match_result": match_result,
                        "final_score": calculate_final_score(match_result),
                        "candidate_id": candidate_id,
                        "source_file": candidate["source_file"],
                        "decision_status": "",
                        "decision_note": "",
                    })

            ranked_candidates = sorted(
                results,
                key=lambda candidate: (
                    candidate["final_score"],
                    len(candidate["match_result"]["matched_skills"]),
                    candidate["resume_data"]["experience_years"],
                ),
                reverse=True,
            )
            run_id = uuid4().hex
            storage.save_run(run_id, jd_text, reviewed_jd, ranked_candidates)
            st.session_state.ranked_candidates = ranked_candidates
            st.session_state.active_run_id = run_id
            st.session_state.active_jd_text = jd_text
            st.session_state.saved_run_selector_next = run_id
            st.session_state.pending_review = None
            st.rerun()


# -------------------------------------------------
# DISPLAY RESULTS
# -------------------------------------------------
if st.session_state.ranked_candidates:

    ranked_candidates = st.session_state.ranked_candidates

    st.subheader("🏆 Candidate Ranking Dashboard")
    if st.session_state.active_jd_text:
        with st.expander("Job description for this run"):
            st.text(st.session_state.active_jd_text)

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
            candidate.setdefault("decision_status", "")
            candidate.setdefault("decision_note", "")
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
                    "Decision status": (
                        candidate.get("decision_status") or "Pending decision"
                    ),
                    "Decision note": candidate.get("decision_note", ""),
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
            status_key = f"decision_status_{candidate['candidate_id']}"
            note_key = f"decision_note_{candidate['candidate_id']}"
            if status_key not in st.session_state:
                st.session_state[status_key] = candidate["decision_status"]
            if note_key not in st.session_state:
                st.session_state[note_key] = candidate["decision_note"]
            with st.form(f"decision_form_{candidate['candidate_id']}"):
                st.markdown("#### Recruiter decision")
                st.caption(
                    "Scores are advisory; this status and note record your judgment."
                )
                decision_status = st.selectbox(
                    "Decision",
                    options=["", *storage.DECISION_STATUSES],
                    format_func=lambda value: value or "Select a decision",
                    key=status_key,
                )
                decision_note = st.text_area(
                    "Required note",
                    key=note_key,
                )
                save_decision = st.form_submit_button("Save recruiter decision")
            if save_decision:
                if not decision_status:
                    st.error("Choose Shortlist, Hold, or Pass before saving.")
                elif not decision_note.strip():
                    st.error("Add a note explaining this decision before saving.")
                else:
                    active_run_id = st.session_state.get("active_run_id")
                    if active_run_id:
                        storage.save_decision(
                            active_run_id,
                            candidate["candidate_id"],
                            decision_status,
                            decision_note,
                        )
                    candidate["decision_status"] = decision_status
                    candidate["decision_note"] = decision_note.strip()
                    st.session_state.ranked_candidates = ranked_candidates
                    st.session_state.decision_saved_message = "Recruiter decision saved."
                    st.rerun()
            elif candidate["decision_status"]:
                st.text(
                    f"Saved decision: {candidate['decision_status']}\n"
                    f"Note: {candidate['decision_note']}"
                )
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

            with st.expander("AI-generated strengths for human review"):
                summaries = candidate.setdefault("summaries", {})
                if "strength" in summaries:
                    st.write(summaries["strength"])
                elif st.button(
                    "Generate AI strengths",
                    key=f"generate_strength_{candidate['candidate_id']}",
                ):
                    prompt = (
                        "Give 3 concise, role-relevant strengths for human review. "
                        "Use only the reviewed structured candidate and job details. "
                        "Do not recommend selection.\n"
                        f"Candidate:{candidate['resume_data']}\n"
                        f"Job:{candidate['jd_data']}"
                    )
                    with st.spinner("Generating AI strengths..."):
                        get_cached_summary(candidate, "strength", prompt)
                    st.session_state.ranked_candidates = ranked_candidates
                    st.rerun()

            with st.expander("Interview questions"):
                if "interview_questions" in candidate:
                    for idx, question in enumerate(
                        candidate["interview_questions"],
                        1,
                    ):
                        st.write(f"{idx}. {question}")
                elif st.button(
                    "Generate interview questions",
                    key=f"generate_interview_{candidate['candidate_id']}",
                ):
                    with st.spinner("Generating interview questions..."):
                        candidate["interview_questions"] = (
                            pipeline.generate_interview_questions(
                                candidate["resume_data"],
                                candidate["jd_data"],
                            )
                        )
                    st.session_state.ranked_candidates = ranked_candidates
                    st.rerun()
            st.markdown("---")

        top_candidate = filtered_candidates[0]
        st.subheader("📌 Candidate role-fit summary")
        st.info(
            f"{top_candidate['resume_data']['name']} has the highest advisory score "
            f"({top_candidate['final_score']}%). This is not a hiring decision."
        )
        with st.expander("AI-generated role-fit summary"):
            summaries = top_candidate.setdefault("summaries", {})
            if "role_fit" in summaries:
                st.write(summaries["role_fit"])
            elif st.button(
                "Generate role-fit summary",
                key=f"generate_role_fit_{top_candidate['candidate_id']}",
            ):
                prompt = (
                    "Summarize the reviewed candidate's role-relevant strengths "
                    "and gaps for human review. Do not describe the candidate as "
                    "ideal or recommend selection.\n"
                    f"Candidate:{top_candidate['resume_data']}\n"
                    f"Job:{top_candidate['jd_data']}"
                )
                with st.spinner("Generating role-fit summary..."):
                    get_cached_summary(top_candidate, "role_fit", prompt)
                st.session_state.ranked_candidates = ranked_candidates
                st.rerun()