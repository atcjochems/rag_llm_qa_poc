# Shell Retail FAQ Assistant

This project is a Retrieval-Augmented Generation (RAG) system designed to answer frequently asked questions (FAQs) about Shell's retail services, particularly Shell Recharge. It leverages a local vector store for document retrieval and a language model to generate accurate, context-aware responses. The system includes a command-line interface, a web-based interface using Streamlit, and an evaluation script to assess performance.

## Project Structure

The project consists of four main Python files, each serving a specific purpose:

### 1. `rag.py`
- **Purpose**: Core implementation of the RAG pipeline.
- **Functionality**:
  - Loads FAQ documents (HTML files) from the `./data/shell-retail/faq` directory.
  - Creates a vector store using FAISS and HuggingFace embeddings (`Qwen/Qwen3-Embedding-0.6B`) for efficient document retrieval.
  - Caches the vector store to avoid rebuilding it on subsequent runs.
  - Uses a language model (`Qwen/Qwen3-1.7B`) to generate answers based on retrieved documents.
  - Provides a `query` method to process user questions and return answers.
- **Key Components**:
  - Document loading and chunking with `DirectoryLoader` and `RecursiveCharacterTextSplitter`.
  - Vector store creation and persistence with FAISS.
  - RAG chain setup using LangChain for retrieval and answer generation.

### 2. `main.py`
- **Purpose**: Command-line interface for querying the RAG system.
- **Functionality**:
  - Accepts a user query as a command-line argument.
  - Initializes the `RAGPipeline` and processes the query to return an answer.
  - Prints the query and the generated answer to the console.
- **Usage**: Run with `python main.py --query "Your question here"`.

### 3. `streamlit.py`
- **Purpose**: Web-based interface for interactive querying.
- **Functionality**:
  - Uses Streamlit to create a simple web app titled "Shell Retail FAQ Assistant."
  - Provides a text input field for users to enter questions.
  - Displays the generated answer from the `RAGPipeline` with a loading spinner.
  - Caches the `RAGPipeline` instance for faster subsequent queries.
- **Usage**: Run with `streamlit run streamlit.py`.

### 4. `evaluation.py`
- **Purpose**: Evaluates the performance of the RAG system.
- **Functionality**:
  - Tests the `RAGPipeline` with a set of predefined questions and ground truth answers.
  - Calculates metrics:
    - **Cosine Similarity**: Measures semantic similarity between generated and ground truth answers using embeddings (`Qwen/Qwen3-Embedding-0.6B`).
    - **Latency**: Measures the time taken to generate answers.
    - **Exact Match**: Checks if the generated answer matches the ground truth exactly (case-insensitive).
  - Saves results to a CSV file (`local_rag_evaluation_results.csv`).
  - Prints a summary of average cosine similarity, latency, and exact match rate.
- **Usage**: Run with `python evaluation.py`.

## Setup and Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd <repository-directory>
   ```

2. **Install dependencies**:
   Ensure you have Python 3.8+ installed. Install the required packages using:
   ```bash
   pip install -r requirements.txt
   ```
   *Note*: You may need to install `torch`, `transformers`, `langchain`, `langchain_community`, `sentence-transformers`, `faiss-cpu` (or `faiss-gpu` for GPU support), `unstructured`, and `streamlit`.

3. **Prepare FAQ data**:
   Place FAQ documents in HTML format in the `./data/shell-retail/faq` directory.

4. **Run the application**:
   - For command-line queries: `python main.py --query "Your question"`
   - For the web interface: `streamlit run streamlit.py`
   - For evaluation: `python evaluation.py`

## Requirements

- Python 3.8+
- Key libraries: `torch`, `transformers`, `langchain`, `langchain_community`, `sentence-transformers`, `faiss-cpu` (or `faiss-gpu`), `unstructured`, `streamlit`, `pandas`
- Optional: CUDA-enabled GPU for faster processing

## Usage Examples

- **Command-line**:
  ```bash
  python main.py --query "Where can I download the Shell Recharge app?"
  ```
  *Output*: "Query: Where can I download the Shell Recharge app?\nAnswer: The Shell Recharge app can be downloaded from Google Play and the App Store."

- **Web Interface**:
  Run `streamlit run streamlit.py`, open the provided URL in a browser, and enter a question like "What are the operating hours for Shell Recharge stations?"

- **Evaluation**:
  Run `python evaluation.py` to generate and save performance metrics for predefined questions.

## Notes

- The vector store is cached in `./vector_store` to speed up initialization after the first run.
- The system uses `Qwen/Qwen3-Embedding-0.6B` for embeddings and `Qwen/Qwen3-1.7B` for answer generation, which can be replaced with other models if needed.
- Ensure sufficient disk space for caching the vector store and model weights.
- The evaluation script assumes the FAQ data is available and correctly formatted.

## Future Improvements

- Enhance prompt engineering for better answer quality.
- Support additional document formats beyond HTML.
- Add more evaluation metrics (e.g., BLEU, ROUGE).
- Optimize for larger datasets or real-time updates.