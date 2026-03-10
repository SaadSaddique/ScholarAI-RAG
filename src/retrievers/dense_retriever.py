class DenseRetriever:
    def __init__(self, vector_store):
        self.vector_store = vector_store

    def retrieve(self, query_vector):
        return self.vector_store.query(query_vector)
