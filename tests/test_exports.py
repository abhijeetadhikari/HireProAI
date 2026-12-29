import csv
from io import BytesIO, StringIO
import unittest

import pdfplumber

from exports import build_csv_export, build_pdf_export


class DecisionExportTests(unittest.TestCase):
    def setUp(self):
        self.candidate = {
            "resume_data": {
                "name": "Sample Candidate",
                "experience_years": 5,
                "education": "B.S.",
            },
            "match_result": {
                "skill_match_score": 100,
                "experience_match_score": 100,
                "education_match_score": 0,
                "education_score_note": "No explicit education requirement.",
                "matched_skills": ["Python"],
                "missing_skills": [],
            },
            "jd_data": {"role": "Engineer"},
            "final_score": 90,
            "decision_status": "Shortlist",
            "decision_note": "Evidence matches the role requirements.",
        }

    def test_csv_includes_decision_status_and_note(self):
        csv_text = build_csv_export([self.candidate]).decode("utf-8-sig")
        row = next(csv.DictReader(StringIO(csv_text)))

        self.assertEqual(row["Decision status"], "Shortlist")
        self.assertEqual(
            row["Decision note"],
            "Evidence matches the role requirements.",
        )

    def test_pdf_includes_decision_status_and_note(self):
        pdf_data = build_pdf_export([self.candidate])
        with pdfplumber.open(BytesIO(pdf_data)) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)

        self.assertIn("Shortlist", text)
        self.assertIn("Evidence matches the role requirements.", text)


if __name__ == "__main__":
    unittest.main()
