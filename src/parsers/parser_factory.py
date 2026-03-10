from .pypdf_parser import PyPDFParser
from .pymupdf_parser import PyMuPDFParser
from .unstructured_parser import UnstructuredParser

def get_parser(name):
    if name == "pypdf":
        return PyPDFParser()
    elif name == "pymupdf":
        return PyMuPDFParser()
    elif name == "unstructured":
        return UnstructuredParser()
    else:
        raise ValueError(f"Unknown parser {name}")
