from io import BytesIO
import unittest

from docx import Document
from reportlab.pdfgen import canvas

from extract import (
    assess_extracted_text,
    extract_text_from_file,
    process_uploaded_resume,
    split_processed_resumes,
)


class ResumeTextExtractionTests(unittest.TestCase):
    def test_extracts_pdf_text(self):
        output = BytesIO()
        document = canvas.Canvas(output)
        document.drawString(72, 720, "Jordan Sample")
        document.drawString(72, 700, "Python developer with five years of experience")
        document.save()

        text = extract_text_from_file(output.getvalue(), "resume.pdf")

        self.assertIn("Jordan Sample", text)
        self.assertIn("Python developer", text)

    def test_extracts_docx_paragraphs_and_tables(self):
        document = Document()
        document.add_paragraph("Jordan Sample")
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Skills"
        table.cell(0, 1).text = "Python and SQL"
        output = BytesIO()
        document.save(output)

        text = extract_text_from_file(output.getvalue(), "resume.docx")

        self.assertIn("Jordan Sample", text)
        self.assertIn("Python and SQL", text)

    def test_text_file_decodes_utf8_bom(self):
        self.assertEqual(
            extract_text_from_file(b"\xef\xbb\xbfResume text", "resume.txt"),
            "Resume text",
        )

    def test_flags_empty_and_corrupted_text_but_accepts_readable_resume(self):
        self.assertIsNotNone(assess_extracted_text(""))
        self.assertIsNotNone(assess_extracted_text("A\ufffd" * 40))
        self.assertIsNone(assess_extracted_text(
            "Jordan Sample is a Python developer with five years of experience."
        ))

    def _file_info(self, content, file_name, candidate_id="candidate-1"):
        return {
            "candidate_id": candidate_id,
            "file_name": file_name,
            "content": content,
            "file_hash": "hash-1",
        }

    def test_unreadable_file_is_a_batch_failure_not_an_exception(self):
        result = process_uploaded_resume(
            self._file_info(b"not-a-resume", "resume.xyz"),
            lambda file_hash, resume_text: self.fail("LLM should not run"),
        )

        self.assertIn("Unsupported resume file type", result["extraction_error"])
        self.assertEqual(result["source_file"], "resume.xyz")
        self.assertEqual(result["resume_data"]["name"], "")

    def test_llm_failure_keeps_resume_text_for_manual_review(self):
        resume_text = (
            "Jordan Sample is a Python developer with five years of experience."
        )

        def fail_extract(file_hash, text):
            self.assertEqual(text, resume_text)
            raise RuntimeError("model unavailable")

        result = process_uploaded_resume(
            self._file_info(resume_text.encode("utf-8"), "resume.txt"),
            fail_extract,
        )

        self.assertIsNone(result["extraction_error"])
        self.assertIn("AI extraction failed", result["extraction_warning"])
        self.assertIn("model unavailable", result["extraction_warning"])
        self.assertEqual(result["resume_text"], resume_text)
        self.assertEqual(result["resume_data"]["skills"], [])

    def test_successful_extraction_calls_llm(self):
        resume_text = (
            "Jordan Sample is a Python developer with five years of experience."
        )
        extracted = {
            "name": "Jordan Sample",
            "skills": ["Python"],
            "experience_years": 5.0,
            "education": "B.S.",
        }

        result = process_uploaded_resume(
            self._file_info(resume_text.encode("utf-8"), "resume.txt"),
            lambda file_hash, text: extracted,
        )

        self.assertIsNone(result["extraction_error"])
        self.assertIsNone(result["extraction_warning"])
        self.assertEqual(result["resume_data"], extracted)

    def test_split_processed_resumes_keeps_successes_and_lists_failures(self):
        successes, failures = split_processed_resumes([
            {
                "source_file": "good.txt",
                "extraction_error": None,
            },
            {
                "source_file": "bad.xyz",
                "extraction_error": "Unsupported resume file type: .xyz",
            },
        ])

        self.assertEqual([item["source_file"] for item in successes], ["good.txt"])
        self.assertEqual([item["source_file"] for item in failures], ["bad.xyz"])


if __name__ == "__main__":
    unittest.main()
