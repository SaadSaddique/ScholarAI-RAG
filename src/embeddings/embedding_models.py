from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    def __init__(self, model_name):

        if model_name == "all-MiniLM-L6-v2":
            self.model = SentenceTransformer("all-MiniLM-L6-v2")

        elif model_name == "E5-small":
            self.model = SentenceTransformer("intfloat/e5-small")

        elif model_name == "BGE-small":
            self.model = SentenceTransformer("BAAI/bge-small-en")

        else:
            raise ValueError("Invalid embedding model")

    # Embed documents (list of text chunks)
    def embed_documents(self, texts):

        embeddings = self.model.encode(texts)

        return embeddings

    # Embed query
    def embed_query(self, query):

        embedding = self.model.encode(query)

        return embedding
