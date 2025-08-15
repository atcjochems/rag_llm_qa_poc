import os
from langchain import hub
from langchain_community.document_loaders import DirectoryLoader, UnstructuredHTMLLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
import logging

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self, data_path, cache_dir="./vector_store"):
        self.data_path = data_path
        self.cache_dir = cache_dir
        self.vector_store = None
        self.qa_chain = None
        self._setup_pipeline()

    def _setup_pipeline(self):
        """
        Creates the vector store and the pipeline for RAG query answering.
        If a vector store already exists on disk, uses that one otherwise makes a new one.
        :return:
        """
        embeddings = HuggingFaceEmbeddings(
            model_name="Qwen/Qwen3-Embedding-0.6B",
            model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
        )
        if os.path.exists(os.path.join(self.cache_dir, "index.faiss")):
            logger.info(f"Loading cached vector store from {self.cache_dir}")
            try:
                self.vector_store = FAISS.load_local(
                    self.cache_dir,
                    embeddings,
                    allow_dangerous_deserialization=True  # Required for loading FAISS index
                )
                logger.info("Cached vector store loaded successfully")
            except Exception as e:
                logger.error(f"Error loading cached vector store: {str(e)}")
                raise
        else:
            logger.info(f"No cached vector store found at {self.cache_dir}. Building new vector store.")
            logger.info(f"Loading documents from {self.data_path}")
            loader = DirectoryLoader(
                self.data_path,
                glob="*.html",
                loader_cls=UnstructuredHTMLLoader
            )
            try:
                documents = loader.load()
                logger.info(f"Loaded {len(documents)} documents")
            except Exception as e:
                logger.error(f"Error loading documents: {str(e)}")
                raise

            # Split documents into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len
            )
            chunks = text_splitter.split_documents(documents)
            logger.info(f"Created {len(chunks)} document chunks")

            self.vector_store = FAISS.from_documents(chunks, embeddings)
            logger.info("Vector store created")

            # Save vector store to cache
            try:
                os.makedirs(self.cache_dir, exist_ok=True)
                self.vector_store.save_local(self.cache_dir)
                logger.info(f"Vector store saved to {self.cache_dir}")
            except Exception as e:
                logger.error(f"Error saving vector store: {str(e)}")
                raise

        model_name="Qwen/Qwen3-1.7B"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)

        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=100,
            device=0 if torch.cuda.is_available() else -1
        )
        llm = HuggingFacePipeline(pipeline=pipe)

        prompt = hub.pull("rlm/rag-prompt")

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        self.qa_chain = (
                {
                    "context": self.vector_store.as_retriever(search_kwargs={"k": 3}) | format_docs, # Retrieve the 3 most relevant docs for RAG.
                    "question": RunnablePassthrough(),
                }
                | prompt
                | llm
                | StrOutputParser()
        )
        logger.info("QA chain initialized")

    def query(self, question):
        logger.info(f"Processing query: {question}")
        result = self.qa_chain.invoke(question)
        answer = result.split('Answer:')[-1].lstrip(' ').lstrip('\n').replace('Assistant: ', '') # Some minor stylistic fixes to the answers the LLM generates. Can be improved by using better LLMs and prompt engineering
        if '\n' in answer:
            return answer.split('\n')[0]
        else:
            return answer
