import streamlit as st
from rag import RAGPipeline

# Initialize RAG pipeline
@st.cache_resource
def load_rag_pipeline():
    return RAGPipeline(data_path="./data/shell-retail/faq")

rag_pipeline = load_rag_pipeline()

# Streamlit app
st.title("Shell Retail FAQ Assistant")
st.write("Ask a question about Shell's retail services, including Shell Recharge")

# Input query
user_query = st.text_input("Enter your question:", "")

# Process query and display result
if user_query:
    with st.spinner("Generating answer..."):
        answer = rag_pipeline.query(user_query)
        st.subheader("Answer:")
        st.write(answer)