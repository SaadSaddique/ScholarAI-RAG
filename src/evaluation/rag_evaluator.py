from difflib import SequenceMatcher

class RAGEvaluator:
    """
    Simple evaluator for RAG pipeline outputs.
    Compares generated answers to ground truth answers using string similarity.
    """

    def __init__(self):
        pass

    def evaluate_similarity(self, generated_answer: str, ground_truth: str) -> float:
        """
        Compute a similarity score between 0 and 1.
        1 means exact match, 0 means completely different.
        """
        return SequenceMatcher(None, generated_answer, ground_truth).ratio()

    def evaluate_exact_match(self, generated_answer: str, ground_truth: str) -> bool:
        """
        Returns True if generated answer matches ground truth exactly.
        """
        return generated_answer.strip() == ground_truth.strip()

    def evaluate_batch(self, generated_answers: list, ground_truths: list) -> dict:
        """
        Evaluate multiple answers at once.
        Returns average similarity and exact match percentage.
        """
        assert len(generated_answers) == len(ground_truths), "Answer and ground truth lists must be same length"

        total_similarity = 0
        exact_matches = 0
        n = len(generated_answers)

        for gen, gt in zip(generated_answers, ground_truths):
            sim = self.evaluate_similarity(gen, gt)
            total_similarity += sim
            if self.evaluate_exact_match(gen, gt):
                exact_matches += 1

        avg_similarity = total_similarity / n
        exact_match_percentage = (exact_matches / n) * 100

        return {
            "average_similarity": avg_similarity,
            "exact_match_percentage": exact_match_percentage
        }
