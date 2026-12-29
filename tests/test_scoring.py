import unittest

from scoring import (
    calculate_final_score,
    find_skill_evidence,
    score_candidate,
    skills_equivalent,
)


class CandidateScoringTests(unittest.TestCase):
    def setUp(self):
        self.resume = {
            "skills": ["Python", "SQL"],
            "experience_years": 6,
            "education": "Master's degree in Computer Science",
        }
        self.job = {
            "required_skills": ["python", "Java"],
            "min_experience": 4,
            "education_requirement": "Bachelor's degree",
        }

    def test_scores_skills_experience_and_explicit_degree_requirement(self):
        result = score_candidate(self.resume, self.job)

        self.assertEqual(result["skill_match_score"], 50)
        self.assertEqual(result["experience_match_score"], 100)
        self.assertEqual(result["education_match_score"], 100)
        self.assertEqual(result["matched_skills"], ["python"])
        self.assertEqual(result["missing_skills"], ["Java"])
        self.assertEqual(calculate_final_score(result), 70)

    def test_education_does_not_increase_score_without_explicit_requirement(self):
        self.job["education_requirement"] = ""

        result = score_candidate(self.resume, self.job)

        self.assertEqual(result["education_match_score"], 0)
        self.assertIn("No explicit education requirement", result["education_score_note"])

    def test_experience_score_is_proportional_and_capped(self):
        self.resume["experience_years"] = 2
        self.job["min_experience"] = 4
        result = score_candidate(self.resume, self.job)
        self.assertEqual(result["experience_match_score"], 50)

        self.resume["experience_years"] = 10
        result = score_candidate(self.resume, self.job)
        self.assertEqual(result["experience_match_score"], 100)

    def test_unknown_education_level_does_not_award_points(self):
        self.job["education_requirement"] = "Relevant academic background"

        result = score_candidate(self.resume, self.job)

        self.assertEqual(result["education_match_score"], 0)
        self.assertIn("not recognized", result["education_score_note"])

    def test_degree_abbreviations_with_punctuation_are_recognized(self):
        self.resume["education"] = "M.S. in Computer Science"
        self.job["education_requirement"] = "B.S. required"

        result = score_candidate(self.resume, self.job)

        self.assertEqual(result["education_match_score"], 100)

    def test_missing_requirements_use_documented_defaults(self):
        self.job["required_skills"] = []
        self.job["min_experience"] = 0

        result = score_candidate(self.resume, self.job)

        self.assertEqual(result["skill_match_score"], 0)
        self.assertEqual(result["experience_match_score"], 100)

    def test_common_skill_aliases_match_and_duplicate_requirements_count_once(self):
        self.resume["skills"] = ["React.js", "JS"]
        self.job["required_skills"] = ["React", "JavaScript", "JS"]

        result = score_candidate(self.resume, self.job)

        self.assertEqual(result["skill_match_score"], 100)
        self.assertEqual(result["matched_skills"], ["React", "JavaScript"])
        self.assertTrue(skills_equivalent("React", "React.js"))
        self.assertTrue(skills_equivalent("JS", "JavaScript"))
        self.assertFalse(skills_equivalent("", ""))

    def test_skill_evidence_returns_source_excerpt_or_none(self):
        source = "Experience:\nBuilt internal tools with Python and SQL.\n"

        self.assertEqual(
            find_skill_evidence(source, "python"),
            "Built internal tools with Python and SQL.",
        )
        self.assertIsNone(find_skill_evidence(source, "Java"))
        self.assertIsNone(find_skill_evidence("Candidate has relevant experience.", "R"))

    def test_skill_evidence_finds_common_aliases(self):
        source = "Built interfaces with React.js and automated tasks with JS."

        self.assertEqual(
            find_skill_evidence(source, "React"),
            source,
        )
        self.assertEqual(
            find_skill_evidence(source, "JavaScript"),
            source,
        )

    def test_javascript_alias_does_not_match_dotted_js_names(self):
        self.assertIsNone(
            find_skill_evidence("Built interfaces with React.js", "JavaScript")
        )
        self.assertIsNone(
            find_skill_evidence("Deployed services on Node.js", "JavaScript")
        )
        self.assertEqual(
            find_skill_evidence("Automated tasks with JS.", "JavaScript"),
            "Automated tasks with JS.",
        )


if __name__ == "__main__":
    unittest.main()
