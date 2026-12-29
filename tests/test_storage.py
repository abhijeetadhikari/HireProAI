from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from storage import (
    initialize_database,
    list_saved_runs,
    load_latest_run,
    load_saved_run,
    save_decision,
    save_run,
)


class SavedRunStorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "runs.sqlite3"
        initialize_database(self.database_path)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_round_trip_run_fields_and_recruiter_decision(self):
        candidate = {
            "candidate_id": "candidate-1",
            "source_file": "resume.txt",
            "resume_text": "Reviewed source text.",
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
            "final_score": 90.0,
            "decision_status": "",
            "decision_note": "",
        }
        jd_data = {
            "role": "Engineer",
            "required_skills": ["Python"],
            "min_experience": 3.0,
            "education_requirement": "",
        }

        save_run(
            "run-1",
            "Original job description",
            jd_data,
            [candidate],
            self.database_path,
        )
        save_decision(
            "run-1",
            "candidate-1",
            "Shortlist",
            "Reviewed evidence supports the criteria.",
            self.database_path,
        )

        saved = load_saved_run("run-1", self.database_path)
        self.assertEqual(saved["jd_text"], "Original job description")
        self.assertEqual(saved["jd_data"], jd_data)
        self.assertEqual(saved["candidates"][0]["resume_data"], candidate["resume_data"])
        self.assertEqual(saved["candidates"][0]["match_result"], candidate["match_result"])
        self.assertEqual(saved["candidates"][0]["final_score"], 90.0)
        self.assertEqual(saved["candidates"][0]["decision_status"], "Shortlist")
        self.assertEqual(
            saved["candidates"][0]["decision_note"],
            "Reviewed evidence supports the criteria.",
        )
        self.assertEqual(list_saved_runs(self.database_path)[0]["run_id"], "run-1")
        self.assertEqual(load_latest_run(self.database_path)["run_id"], "run-1")

    def test_decision_requires_allowed_status_and_nonempty_note(self):
        save_run(
            "run-2",
            "JD",
            {"role": "Engineer"},
            [{
                "candidate_id": "candidate-2",
                "resume_data": {},
                "match_result": {},
                "final_score": 0,
            }],
            self.database_path,
        )

        with self.assertRaises(ValueError):
            save_decision(
                "run-2",
                "candidate-2",
                "Maybe",
                "Need more review.",
                self.database_path,
            )
        with self.assertRaises(ValueError):
            save_decision(
                "run-2",
                "candidate-2",
                "Pass",
                " ",
                self.database_path,
            )


if __name__ == "__main__":
    unittest.main()
