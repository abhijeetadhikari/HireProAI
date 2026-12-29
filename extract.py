from PyPDF2 import PdfReader


def extract_text_from_file(file) -> str:
    if file.type == "application/pdf":
        pdf = PdfReader(file)
        return "".join(page.extract_text() or "" for page in pdf.pages)
    return file.read().decode("utf-8")
