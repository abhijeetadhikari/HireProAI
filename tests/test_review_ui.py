import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from pipeline import HiringPipeline
import storage


class HumanReviewUiTests(unittest.TestCase):
    def setUp(self):
        self.previous_database_path = os.environ.get("HIREPROAI_DB_PATH")
        self.database_directory = TemporaryDirectory()
        os.environ["HIREPROAI_DB_PATH"] = str(
            Path(self.database_directory.name) / "test-runs.sqlite3"
        )

    def tearDown(self):
        if self.previous_database_path is None:
            os.environ.pop("HIREPROAI_DB_PATH", None)
        else:
            os.environ["HIREPROAI_DB_PATH"] = self.previous_database_path
        self.database_directory.cleanup()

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

    def test_scoring_is_local_and_ai_content_is_generated_on_demand(self):
        previous_api_key = os.environ.get("GOOGLE_API_KEY")
        os.environ["GOOGLE_API_KEY"] = "ui-test-placeholder"
        try:
            candidate_id = "lazy-review-test"
            with (
                patch.object(
                    HiringPipeline,
                    "generate_interview_questions",
                    return_value=["Tell me about a Python project."],
                ) as generate_questions,
                patch.object(
                    HiringPipeline,
                    "generate_summary",
                    return_value="Reviewed candidate summary.",
                ) as generate_summary,
            ):
                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "app.py"),
                    default_timeout=20,
                ).run()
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
                app.session_state["review_acknowledgement"] = True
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

                generate_questions.assert_not_called()
                generate_summary.assert_not_called()
                candidate = app.session_state["ranked_candidates"][0]
                self.assertEqual(candidate["final_score"], 90)
                self.assertNotIn("interview_questions", candidate)

                interview_button = next(
                    button for button in app.button
                    if button.label == "Generate interview questions"
                )
                interview_button.click().run()

                generate_questions.assert_called_once_with(
                    candidate["resume_data"],
                    candidate["jd_data"],
                )
                self.assertEqual(
                    app.session_state["ranked_candidates"][0]["interview_questions"],
                    ["Tell me about a Python project."],
                )
                generate_summary.assert_not_called()

                strengths_button = next(
                    button for button in app.button
                    if button.label == "Generate AI strengths"
                )
                strengths_button.click().run()
                generate_summary.assert_called_once()
        finally:
            if previous_api_key is None:
                os.environ.pop("GOOGLE_API_KEY", None)
            else:
                os.environ["GOOGLE_API_KEY"] = previous_api_key

    def test_suspicious_extraction_requires_manual_review_before_scoring(self):
        previous_api_key = os.environ.get("GOOGLE_API_KEY")
        os.environ["GOOGLE_API_KEY"] = "ui-test-placeholder"
        try:
            candidate_id = "unreadable-resume-test"
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"),
                default_timeout=20,
            ).run()
            app.session_state["pending_review"] = {
                "candidates": [{
                    "candidate_id": candidate_id,
                    "source_file": "scanned.pdf",
                    "resume_text": "",
                    "resume_data": {
                        "name": "",
                        "skills": [],
                        "experience_years": 0.0,
                        "education": "",
                    },
                    "extraction_warning": "No text could be extracted.",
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
            app.session_state["review_acknowledgement"] = True
            app.session_state[f"review_name_{candidate_id}"] = "Sample Candidate"
            app.session_state[f"review_skills_{candidate_id}"] = ""
            app.session_state[f"review_experience_{candidate_id}"] = 0.0
            app.session_state[f"review_education_{candidate_id}"] = ""
            app.run()

            self.assertTrue(any(
                "No text could be extracted" in warning.value
                for warning in app.warning
            ))
            submit = next(
                button for button in app.button
                if button.label == "Confirm review and calculate advisory scores"
            )
            submit.click().run()
            self.assertEqual(
                [error.value for error in app.error],
                [
                    "Manually verify and confirm the candidate details for each file "
                    "with an extraction warning before scoring."
                ],
            )
            self.assertIsNone(app.session_state["ranked_candidates"])

            app.session_state[f"review_extraction_ack_{candidate_id}"] = True
            app.session_state[f"review_skills_{candidate_id}"] = "Python"
            app.run()
            submit = next(
                button for button in app.button
                if button.label == "Confirm review and calculate advisory scores"
            )
            submit.click().run()
            self.assertEqual(
                app.session_state["ranked_candidates"][0]["resume_data"]["skills"],
                ["Python"],
            )
        finally:
            if previous_api_key is None:
                os.environ.pop("GOOGLE_API_KEY", None)
            else:
                os.environ["GOOGLE_API_KEY"] = previous_api_key

    def test_resume_text_skill_suggestion_requires_reviewer_confirmation(self):
        previous_api_key = os.environ.get("GOOGLE_API_KEY")
        os.environ["GOOGLE_API_KEY"] = "ui-test-placeholder"
        try:
            candidate_ids = ["confirmed-suggestion", "unconfirmed-suggestion"]
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"),
                default_timeout=20,
            ).run()
            app.session_state["pending_review"] = {
                "candidates": [
                    {
                        "candidate_id": candidate_id,
                        "source_file": f"{candidate_id}.txt",
                        "resume_text": "Built production applications with JavaScript.",
                        "resume_data": {
                            "name": f"Candidate {index}",
                            "skills": [],
                            "experience_years": 5.0,
                            "education": "B.S.",
                        },
                    }
                    for index, candidate_id in enumerate(candidate_ids, 1)
                ],
                "jd_data": {
                    "role": "Engineer",
                    "required_skills": ["JavaScript"],
                    "min_experience": 3.0,
                    "education_requirement": "",
                },
            }
            app.session_state["review_role"] = "Engineer"
            app.session_state["review_required_skills"] = "JavaScript"
            app.session_state["review_min_experience"] = 3.0
            app.session_state["review_education_requirement"] = ""
            app.session_state["review_acknowledgement"] = True
            for index, candidate_id in enumerate(candidate_ids, 1):
                app.session_state[f"review_name_{candidate_id}"] = f"Candidate {index}"
                app.session_state[f"review_skills_{candidate_id}"] = ""
                app.session_state[f"review_experience_{candidate_id}"] = 5.0
                app.session_state[f"review_education_{candidate_id}"] = "B.S."
            app.run()

            suggestion_key = (
                f"review_skill_suggestion_{candidate_ids[0]}_0_JavaScript"
            )
            app.session_state[suggestion_key] = True
            app.run()
            self.assertTrue(any(
                "Built production applications with JavaScript."
                in code.value
                for code in app.code
            ))

            submit = next(
                button for button in app.button
                if button.label == "Confirm review and calculate advisory scores"
            )
            submit.click().run()

            candidates_by_id = {
                candidate["candidate_id"]: candidate
                for candidate in app.session_state["ranked_candidates"]
            }
            self.assertEqual(
                candidates_by_id[candidate_ids[0]]["match_result"]["matched_skills"],
                ["JavaScript"],
            )
            self.assertEqual(
                candidates_by_id[candidate_ids[1]]["match_result"]["matched_skills"],
                [],
            )
        finally:
            if previous_api_key is None:
                os.environ.pop("GOOGLE_API_KEY", None)
            else:
                os.environ["GOOGLE_API_KEY"] = previous_api_key

    def test_review_lists_skipped_files_and_keeps_successful_candidates(self):
        previous_api_key = os.environ.get("GOOGLE_API_KEY")
        os.environ["GOOGLE_API_KEY"] = "ui-test-placeholder"
        try:
            candidate_id = "kept-candidate"
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"),
                default_timeout=20,
            ).run()
            app.session_state["pending_review"] = {
                "candidates": [{
                    "candidate_id": candidate_id,
                    "source_file": "good.txt",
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
                "extraction_failures": [{
                    "source_file": "corrupt.pdf",
                    "extraction_error": "No /Root object! - Is this really a PDF?",
                }],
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

            self.assertTrue(any(
                "Skipped corrupt.pdf" in error.value
                and "Is this really a PDF?" in error.value
                for error in app.error
            ))
            self.assertTrue(any(
                "good.txt" in markdown.value
                for markdown in app.markdown
            ))
        finally:
            if previous_api_key is None:
                os.environ.pop("GOOGLE_API_KEY", None)
            else:
                os.environ["GOOGLE_API_KEY"] = previous_api_key

    def test_recruiter_decision_requires_a_note_and_is_saved(self):
        previous_api_key = os.environ.get("GOOGLE_API_KEY")
        os.environ["GOOGLE_API_KEY"] = "ui-test-placeholder"
        try:
            candidate_id = "decision-log-test"
            candidate = {
                "candidate_id": candidate_id,
                "source_file": "sample.txt",
                "resume_text": "Python developer with five years of experience.",
                "resume_data": {
                    "name": "Sample Candidate",
                    "skills": ["Python"],
                    "experience_years": 5.0,
                    "education": "B.S.",
                },
                "jd_data": {
                    "role": "Engineer",
                    "required_skills": ["Python"],
                    "min_experience": 3.0,
                    "education_requirement": "",
                },
                "match_result": {
                    "skill_match_score": 100,
                    "experience_match_score": 100,
                    "education_match_score": 0,
                    "education_score_note": "No explicit education requirement.",
                    "matched_skills": ["Python"],
                    "missing_skills": [],
                },
                "final_score": 90,
            }
            run_id = "decision-log-run"
            storage.initialize_database()
            storage.save_run(
                run_id,
                "Engineer job description",
                candidate["jd_data"],
                [candidate],
            )
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"),
                default_timeout=20,
            ).run()
            saved_candidate = app.session_state["ranked_candidates"][0]

            status_key = f"decision_status_{candidate_id}"
            note_key = f"decision_note_{candidate_id}"
            app.session_state[status_key] = "Shortlist"
            app.session_state[note_key] = ""
            app.run()
            save = next(
                button for button in app.button
                if button.label == "Save recruiter decision"
            )
            save.click().run()
            self.assertEqual(
                [error.value for error in app.error],
                ["Add a note explaining this decision before saving."],
            )
            self.assertEqual(saved_candidate.get("decision_status"), "")

            app.session_state[note_key] = "Evidence matches the role requirements."
            app.run()
            save = next(
                button for button in app.button
                if button.label == "Save recruiter decision"
            )
            save.click().run()

            saved_candidate = app.session_state["ranked_candidates"][0]
            self.assertEqual(saved_candidate["decision_status"], "Shortlist")
            self.assertEqual(
                saved_candidate["decision_note"],
                "Evidence matches the role requirements.",
            )
            persisted_candidate = storage.load_saved_run(run_id)["candidates"][0]
            self.assertEqual(persisted_candidate["decision_status"], "Shortlist")
            self.assertEqual(
                persisted_candidate["decision_note"],
                "Evidence matches the role requirements.",
            )
        finally:
            if previous_api_key is None:
                os.environ.pop("GOOGLE_API_KEY", None)
            else:
                os.environ["GOOGLE_API_KEY"] = previous_api_key

    def test_latest_saved_run_is_restored_on_a_fresh_app_session(self):
        run_id = "restore-run-test"
        candidate_id = "restore-candidate-test"
        storage.initialize_database()
        storage.save_run(
            run_id,
            "We need an engineer.",
            {
                "role": "Engineer",
                "required_skills": ["Python"],
                "min_experience": 3.0,
                "education_requirement": "",
            },
            [{
                "candidate_id": candidate_id,
                "source_file": "sample.txt",
                "resume_text": "Python developer.",
                "resume_data": {
                    "name": "Sample Candidate",
                    "skills": ["Python"],
                    "experience_years": 5.0,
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
                "final_score": 90,
                "decision_status": "Hold",
                "decision_note": "Review the experience evidence.",
            }],
        )
        previous_api_key = os.environ.get("GOOGLE_API_KEY")
        os.environ["GOOGLE_API_KEY"] = "ui-test-placeholder"
        try:
            app = AppTest.from_file(
                str(Path(__file__).resolve().parents[1] / "app.py"),
                default_timeout=20,
            ).run()

            self.assertEqual(app.session_state["active_run_id"], run_id)
            self.assertEqual(
                app.session_state["active_jd_text"],
                "We need an engineer.",
            )
            restored_candidate = app.session_state["ranked_candidates"][0]
            self.assertEqual(restored_candidate["candidate_id"], candidate_id)
            self.assertEqual(restored_candidate["decision_status"], "Hold")
            self.assertEqual(
                restored_candidate["decision_note"],
                "Review the experience evidence.",
            )
        finally:
            if previous_api_key is None:
                os.environ.pop("GOOGLE_API_KEY", None)
            else:
                os.environ["GOOGLE_API_KEY"] = previous_api_key


if __name__ == "__main__":
    unittest.main()
