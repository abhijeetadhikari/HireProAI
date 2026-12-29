from io import BytesIO
import unittest

from docx import Document
from reportlab.pdfgen import canvas

from extract import assess_extracted_text, extract_text_from_file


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


if __name__ == "__main__":
    unittest.main()
