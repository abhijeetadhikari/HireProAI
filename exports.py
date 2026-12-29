import csv
import io
from html import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


EXPORT_FIELDS = [
    "Candidate",
    "Source file",
    "Role",
    "Decision status",
    "Decision note",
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
            "Decision status": candidate.get("decision_status") or "Pending decision",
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
