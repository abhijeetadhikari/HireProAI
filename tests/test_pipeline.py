from concurrent.futures import ThreadPoolExecutor
import time
import unittest
from unittest.mock import Mock, patch

from pipeline import HiringPipeline


class ResumeExtractionCacheTests(unittest.TestCase):
    def make_pipeline(self):
        model = Mock()
        structured_model = Mock()
        result = Mock()
        result.model_dump.return_value = {
            "name": "Sample Candidate",
            "skills": ["Python"],
            "experience_years": 5.0,
            "education": "B.S.",
        }

        def invoke(prompt):
            time.sleep(0.02)
            return result

        structured_model.invoke.side_effect = invoke
        model.with_structured_output.return_value = structured_model
        patcher = patch("pipeline.ChatGoogleGenerativeAI", return_value=model)
        patcher.start()
        self.addCleanup(patcher.stop)
        return HiringPipeline("test-api-key"), structured_model

    def test_cache_uses_file_hash_and_model_and_returns_independent_data(self):
        pipeline, structured_model = self.make_pipeline()

        first_result = pipeline.extract_resume_for_file("hash-a", "resume text")
        first_result["skills"].append("Changed by caller")

        cached_result = pipeline.extract_resume_for_file("hash-a", "resume text")
        self.assertEqual(cached_result["skills"], ["Python"])
        self.assertEqual(structured_model.invoke.call_count, 1)

        pipeline.extract_resume_for_file("hash-b", "resume text")
        self.assertEqual(structured_model.invoke.call_count, 2)

        pipeline.model_name = "different-model"
        pipeline.extract_resume_for_file("hash-a", "resume text")
        self.assertEqual(structured_model.invoke.call_count, 3)

    def test_concurrent_requests_for_same_file_share_one_llm_call(self):
        pipeline, structured_model = self.make_pipeline()

        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(
                lambda _: pipeline.extract_resume_for_file(
                    "same-hash",
                    "same resume text",
                ),
                range(4),
            ))

        self.assertEqual(structured_model.invoke.call_count, 1)
        self.assertEqual(
            [result["name"] for result in results],
            ["Sample Candidate"] * 4,
        )


if __name__ == "__main__":
    unittest.main()
