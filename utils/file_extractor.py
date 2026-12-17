# utils/file_extractor.py
# Extract text from TXT, PDF, DOCX, PPTX

import PyPDF2
from docx import Document
from pptx import Presentation

def extract_text_from_pdf(file):
    try:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for p in reader.pages:
            pg = p.extract_text()
            if pg:
                text += pg + "\n"
        return text
    except:
        return None


def extract_text_from_docx(file):
    try:
        doc = Document(file)
        return "\n".join(p.text for p in doc.paragraphs)
    except:
        return None


def extract_text_from_pptx(file):
    try:
        pres = Presentation(file)
        out = []
        for slide in pres.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    out.append(shape.text)
        return "\n".join(out)
    except:
        return None


def extract_course_text(file):
    """Unified extractor."""
    name = file.name.lower()

    if name.endswith(".txt"):
        return file.read().decode("utf-8")
    if name.endswith(".pdf"):
        return extract_text_from_pdf(file)
    if name.endswith(".docx"):
        return extract_text_from_docx(file)
    if name.endswith(".pptx"):
        return extract_text_from_pptx(file)
    return None
