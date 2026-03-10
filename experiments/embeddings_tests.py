from src.parsers.parser_factory import get_parser
from src.processing.text_splitter import split_text
from src.embeddings.embedding_models import get_embedding_model
from src.evaluation.rag_evaluator import RAGEvaluator
from src.rag.rag_pipeline import RAGPipeline
from config.model_config import CONFIG

# Initialize evaluator
evaluator = RAGEvaluator()

parser = get_parser("pymupdf")
pdf_file = "data/raw_papers/sample_paper.pdf"
text = parser.parse(pdf_file)
chunks = split_text(text, size=500, overlap=50)

models = ["all-MiniLM-L6-v2", "E5-small", "BGE-small"]

# Example ground truth questions & answers (for demo)
ground_truths = {
    "What is the topic of the paper?": "Machine Learning",
    "Which model is used?": "Random Forest"
}

for model_name in models:
    embedder = get_embedding_model(model_name)
    vectors = embedder.embed(chunks)
    print(f"Model: {model_name}, Generated embeddings for {len(chunks)} chunks")

    # Run RAG pipeline for evaluation
    config = CONFIG.copy()
    config['embedding_model'] = model_name
    pipeline = RAGPipeline(config)
    pipeline.vector_store.add_texts(chunks, vectors=vectors)

    print(f"--- Evaluation for {model_name} ---")
    for question, gt_answer in ground_truths.items():
        answer, retrieved = pipeline.query(question, return_context=True)
        sim = evaluator.evaluate_similarity(answer, gt_answer)
        exact = evaluator.evaluate_exact_match(answer, gt_answer)
        print(f"Q: {question}")
        print(f"Answer: {answer}")
        print(f"Ground Truth: {gt_answer}")
        print(f"Similarity: {sim:.2f}, Exact Match: {exact}")
        print(f"Retrieved Chunks: {retrieved[:2]}...\n")
