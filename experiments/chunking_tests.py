from src.processing.text_splitter import split_text
from src.parsers.parser_factory import get_parser

parser = get_parser("pymupdf")
pdf_file = "data/raw_papers/sample_paper.pdf"
text = parser.parse(pdf_file)

chunk_sizes = [500, 1000, 1500]
for size in chunk_sizes:
    chunks = split_text(text, size=size, overlap=50)
    print(f"Chunk size: {size}, Total chunks: {len(chunks)}")
