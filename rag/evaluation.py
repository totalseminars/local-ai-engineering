# rag/evaluation.py
# RAG EVALUATION: measuring retrieval and answer quality
from __future__ import annotations

from rag.pipeline import RAGPipeline


class RAGEvaluator:
    """Practical RAG evaluation without a commercial platform."""

    def __init__(self, pipeline: RAGPipeline, llm_client):
        self.pipeline = pipeline
        self.client = llm_client

    def evaluate_retrieval(self, test_cases: list[dict]) -> dict:
        """
        Measure retrieval quality.
        test_cases: [{"query": "...", "expected_source": "doc.pdf"}]
        Metric: Hit Rate: did the expected source appear in the top-K results?
        """
        hits = 0
        top_scores = []
        for case in test_cases:
            retrieved = self.pipeline.retriever.retrieve(case["query"])   # once per case
            sources = [r["metadata"].get("source", "") for r in retrieved]
            if any(case["expected_source"] in s for s in sources):
                hits += 1
            if retrieved:
                top_scores.append(retrieved[0]["score"])

        hit_rate = hits / len(test_cases)
        avg_score = sum(top_scores) / len(test_cases)

        return {"hit_rate": hit_rate, "avg_top_score": avg_score, "n_cases": len(test_cases)}

    def evaluate_answers(self, test_cases: list[dict]) -> dict:
        """
        LLM-as-judge: use the LLM itself to assess answer quality.
        test_cases: [{"question": "...", "expected_answer": "..."}]
        """
        scores = []
        for case in test_cases:
            result = self.pipeline.query(case["question"], self.client)
            judge_prompt = f"""Rate this answer from 1-5 on accuracy and completeness.
Question: {case['question']}
Expected: {case['expected_answer']}
Actual: {result['answer']}
Respond with only a number 1-5."""
            score_str = self.client.complete(judge_prompt, max_tokens=5)
            try:
                scores.append(int(score_str.strip()[0]))
            except (ValueError, IndexError):
                scores.append(3)

        return {"avg_score": sum(scores) / len(scores), "scores": scores}
