import os
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


class HumanReviewUiTests(unittest.TestCase):
    def test_scoring_requires_human_review_acknowledgement(self):
        previous_api_key = os.environ.get("GOOGLE_API_KEY")
        os.environ["GOOGLE_API_KEY"] = "ui-test-placeholder"
        try:
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"),
                default_timeout=20,
            ).run()
            candidate_id = "review-test"
            app.session_state["pending_review"] = {
                "candidates": [{
                    "candidate_id": candidate_id,
                    "source_file": "sample.txt",
                    "resume_text": "Python developer with 5 years experience.",
                    "resume_data": {
                        "name": "Sample Candidate",
                        "skills": ["Python"],
                        "experience_years": 5.0,
                        "education": "B.S.",
                    },
                }],
                "jd_data": {
                    "role": "Engineer",
                    "required_skills": ["Python"],
                    "min_experience": 3.0,
                    "education_requirement": "",
                },
            }
            app.session_state["review_role"] = "Engineer"
            app.session_state["review_required_skills"] = "Python"
            app.session_state["review_min_experience"] = 3.0
            app.session_state["review_education_requirement"] = ""
            app.session_state["review_acknowledgement"] = False
            app.session_state[f"review_name_{candidate_id}"] = "Sample Candidate"
            app.session_state[f"review_skills_{candidate_id}"] = "Python"
            app.session_state[f"review_experience_{candidate_id}"] = 5.0
            app.session_state[f"review_education_{candidate_id}"] = "B.S."
            app.run()

            submit = next(
                button for button in app.button
                if button.label == "Confirm review and calculate advisory scores"
            )
            submit.click().run()

            self.assertEqual(
                [error.value for error in app.error],
                ["Review and acknowledge the source details before calculating scores."],
            )
            self.assertIsNone(app.session_state["ranked_candidates"])
        finally:
            if previous_api_key is None:
                os.environ.pop("GOOGLE_API_KEY", None)
            else:
                os.environ["GOOGLE_API_KEY"] = previous_api_key


if __name__ == "__main__":
    unittest.main()
