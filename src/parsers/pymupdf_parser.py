import fitz  # PyMuPDF


class PyMuPDFParser:

    def parse(self, file_path):

        doc = fitz.open(file_path)

        text = ""

        for page in doc:
            text += page.get_text()

        return text
