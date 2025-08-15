from sentence_transformers import util
import torch
import pandas as pd
# from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from rag import RAGPipeline


class LocalEvaluator:
    def __init__(self):
        # Initialize embedding model
        self.embedding_model = HuggingFaceEmbeddings(
            model_name="Qwen/Qwen3-Embedding-0.6B",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )

    def calculate_cosine_similarity(self, text1: str, text2: str) -> float:
        """Calculate cosine similarity between two texts locally"""
        emb1 = self.embedding_model.embed_query(text1)
        emb2 = self.embedding_model.embed_query(text2)

        tensor1 = torch.tensor(emb1)
        tensor2 = torch.tensor(emb2)

        return util.cos_sim(tensor1, tensor2).item()


def evaluate_rag_locally():
    # Initialize components
    rag_pipeline = RAGPipeline(data_path="./data/shell-retail/faq")
    evaluator = LocalEvaluator()

    # Use some mock question and answer data to evaluate against
    eval_data = {
        "question": [
            "Where can I download the Shell Recharge app?",
            "What are the operating hours for Shell Recharge stations?",
            "How much does it cost to charge at Shell stations?"
        ],
        "ground_truth": [
            "The Shell Recharge app can be downloaded from Google Play and the App Store.",
            "Shell Recharge stations are typically available 24/7, but some locations may have restricted hours.",
            "Pricing varies by location and time of use. Check the app for specific station pricing."
        ]
    }

    results = []
    for i in range(len(eval_data["question"])):
        question = eval_data["question"][i]
        ground_truth = eval_data["ground_truth"][i]

        # Get RAG answer
        start_time = pd.Timestamp.now()
        answer = rag_pipeline.query(question)
        end_time = pd.Timestamp.now()
        latency = (end_time - start_time).total_seconds()

        # Calculate metrics
        similarity = evaluator.calculate_cosine_similarity(answer, ground_truth)

        results.append({
            "question": question,
            "answer": answer,
            "ground_truth": ground_truth,
            "cosine_similarity": similarity,
            "latency_seconds": latency,
            "exact_match": answer.lower() == ground_truth.lower()  # Bonus metric
        })

    df = pd.DataFrame(results)
    df.to_csv("local_rag_evaluation_results.csv", index=False, sep=';', decimal=',')
    print(f"Evaluation results saved to local_rag_evaluation_results.csv")

    # Print summary
    print("\nEvaluation Summary:")
    print(f"Average Cosine Similarity: {df['cosine_similarity'].mean():.3f}")
    print(f"Average Latency: {df['latency_seconds'].mean():.3f} seconds")
    print(f"Exact Match Rate: {df['exact_match'].mean():.1%}")

    return df


if __name__ == "__main__":
    results_df = evaluate_rag_locally()
    print("\nDetailed Results:")
    print(results_df[["question", "cosine_similarity", "latency_seconds", "exact_match"]])