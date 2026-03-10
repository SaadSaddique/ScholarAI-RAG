from src.parsers.parser_factory import get_parser
import os

pdf_folder = "data/raw_papers"
parsers = ["pypdf", "pymupdf", "unstructured"]

for parser_name in parsers:
    parser = get_parser(parser_name)
    for pdf_file in os.listdir(pdf_folder):
        if pdf_file.endswith(".pdf"):
            text = parser.parse(os.path.join(pdf_folder, pdf_file))
            print(f"Parser: {parser_name}, File: {pdf_file}, Length: {len(text)}")
