from io import BytesIO

from PyPDF2 import PdfReader


def extract_text_from_file(file_content: bytes, content_type: str) -> str:
    if content_type == "application/pdf":
        pdf = PdfReader(BytesIO(file_content))
        return "".join(page.extract_text() or "" for page in pdf.pages)
    return file_content.decode("utf-8")
