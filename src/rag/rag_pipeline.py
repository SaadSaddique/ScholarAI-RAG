# src/rag/rag_pipeline.py

from src.parsers.pypdf_parser import PyPDFParser
from src.parsers.pymupdf_parser import PyMuPDFParser
from src.parsers.unstructured_parser import UnstructuredParser
from src.processing.text_chunker import TextChunker
from src.embeddings.embedding_models import EmbeddingModel
from src.vectorstores.faiss_store import FAISSStore
from src.llms.gpt_llm import OpenAILLM


class RAGPipeline:

    def __init__(self, config):
        self.config = config

        # Parser
        if config["parser"] == "pypdf":
            self.parser = PyPDFParser()
        elif config["parser"] == "pymupdf":
            self.parser = PyMuPDFParser()
        elif config["parser"] == "unstructured":
            self.parser = UnstructuredParser()
        else:
            raise ValueError("Invalid parser")

        # Chunker
        self.chunker = TextChunker(
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"]
        )

        # Embedding model
        self.embedding_model = EmbeddingModel(config["embedding_model"])

        # Vector store
        self.vector_store = FAISSStore()

        # LLM
        self.llm = OpenAILLM(config["llm"])

    def run(self, file_path):

        print("Parsing PDF...")
        text = self.parser.parse(file_path)

        print("Chunking text...")
        chunks = self.chunker.chunk(text)

        print("Generating embeddings...")
        embeddings = self.embedding_model.embed_documents(chunks)

        print("Storing embeddings in FAISS...")
        self.vector_store.store(chunks, embeddings)

        print(f"Pipeline completed! {len(chunks)} chunks stored.")

    def query(self, question, context=""):

        print("Embedding query...")

        query_embedding = self.embedding_model.embed_query(question)

        print("Retrieving relevant chunks...")

        docs = self.vector_store.search(query_embedding)

        retrieved_context = "\n".join(docs)

        # combine conversation history with retrieved docs
        full_context = f"{context}\n\n{retrieved_context}" if context else retrieved_context

        prompt = f"""
Use the following context to answer the question.

Context:
{full_context}

Question:
{question}

Answer:
"""

        answer = self.llm.generate(prompt)

        return answer
