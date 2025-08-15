import argparse
from rag import RAGPipeline

def main():
    parser = argparse.ArgumentParser(description="Shell Retail FAQ Query System")
    parser.add_argument("--query", type=str, required=True, help="User query to process")
    args = parser.parse_args()

    rag_pipeline = RAGPipeline(data_path="./data/shell-retail/faq")

    response = rag_pipeline.query(args.query)
    print(f"Query: {args.query}")
    print(f"Answer: {response}")

if __name__ == "__main__":
    main()