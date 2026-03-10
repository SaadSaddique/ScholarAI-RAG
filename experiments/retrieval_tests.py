from src.vectorstores.faiss_store import FAISSStore

from src.evaluation.rag_evaluator import RAGEvaluator

texts = ["This is a test chunk.", "Another chunk for retrieval."]
query = "test retrieval"

# Initialize evaluator
evaluator = RAGEvaluator()

# FAISS
faiss_store = FAISSStore()
faiss_store.add_texts(texts)
results = faiss_store.query(None)  # dummy query vector
print("FAISS Results:", results)

# Compute evaluation (dummy example)
ground_truths = ["This is a test chunk."]
for gt in ground_truths:
    for r in results:
        sim = evaluator.evaluate_similarity(r, gt)
        exact = evaluator.evaluate_exact_match(r, gt)
        print(f"Retrieved: {r}, Ground Truth: {gt}, Similarity: {sim:.2f}, Exact: {exact}")