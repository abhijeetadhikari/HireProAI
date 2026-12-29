import re
from io import BytesIO
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import pdfplumber
from docx import Document

def empty_resume_data():
    return {
        "name": "",
        "skills": [],
        "experience_years": 0.0,
        "education": "",
    }


def extract_text_from_file(file_content: bytes, file_name: str) -> str:
    extension = Path(file_name).suffix.casefold()
    if extension == ".pdf":
        with pdfplumber.open(BytesIO(file_content)) as pdf:
            return "\n".join(
                page.extract_text(layout=True) or ""
                for page in pdf.pages
            )
    if extension == ".docx":
        document = Document(BytesIO(file_content))
        lines = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]
        for table in document.tables:
            for row in table.rows:
                row_text = "\t".join(cell.text.strip() for cell in row.cells)
                if row_text.strip():
                    lines.append(row_text)
        return "\n".join(lines)
    if extension == ".txt":
        return file_content.decode("utf-8-sig")
    raise ValueError(f"Unsupported resume file type: {extension or 'unknown'}")


def assess_extracted_text(text: str) -> Optional[str]:
    stripped = text.strip()
    if not stripped:
        return (
            "No text could be extracted. The file may be a scanned PDF; "
            "upload an OCR-readable PDF, DOCX, or TXT instead."
        )

    content = [character for character in stripped if not character.isspace()]
    alphanumeric_count = sum(character.isalnum() for character in content)
    word_count = len(re.findall(r"[^\W_]+", stripped, flags=re.UNICODE))
    if alphanumeric_count < 20 or word_count < 5:
        return (
            "Very little readable text was extracted. Review the original file "
            "and manually correct the candidate details before scoring."
        )

    malformed_count = sum(
        character == "\ufffd"
        or (ord(character) < 32 and not character.isspace())
        for character in content
    )
    if malformed_count / len(content) > 0.02:
        return (
            "The extracted text contains many unreadable characters. Review the "
            "original file and manually correct the candidate details before scoring."
        )
    if alphanumeric_count / len(content) < 0.3:
        return (
            "The extracted text looks corrupted or mostly unreadable. Review the "
            "original file and manually correct the candidate details before scoring."
        )
    return None


def process_uploaded_resume(
    file_info: dict,
    extract_resume_for_file: Callable[[str, str], dict],
) -> dict:
    try:
        resume_text = extract_text_from_file(
            file_info["content"],
            file_info["file_name"],
        )
    except Exception as error:
        return {
            "candidate_id": file_info["candidate_id"],
            "source_file": file_info["file_name"],
            "resume_text": "",
            "resume_data": empty_resume_data(),
            "extraction_warning": None,
            "extraction_error": str(error),
        }

    extraction_warning = assess_extracted_text(resume_text)
    if extraction_warning:
        return {
            "candidate_id": file_info["candidate_id"],
            "source_file": file_info["file_name"],
            "resume_text": resume_text,
            "resume_data": empty_resume_data(),
            "extraction_warning": extraction_warning,
            "extraction_error": None,
        }

    try:
        resume_data = extract_resume_for_file(
            file_info["file_hash"],
            resume_text,
        )
    except Exception as error:
        return {
            "candidate_id": file_info["candidate_id"],
            "source_file": file_info["file_name"],
            "resume_text": resume_text,
            "resume_data": empty_resume_data(),
            "extraction_warning": (
                f"AI extraction failed ({error}). Review the original file "
                "and enter candidate details manually before scoring."
            ),
            "extraction_error": None,
        }

    return {
        "candidate_id": file_info["candidate_id"],
        "source_file": file_info["file_name"],
        "resume_text": resume_text,
        "resume_data": resume_data,
        "extraction_warning": None,
        "extraction_error": None,
    }


def split_processed_resumes(results: List[dict]) -> Tuple[List[dict], List[dict]]:
    successes = []
    failures = []
    for result in results:
        if result.get("extraction_error"):
            failures.append(result)
        else:
            successes.append(result)
    return successes, failures
