# ui/streamlit_app.py
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
from src.rag.rag_pipeline import RAGPipeline
from config.model_config import CONFIG

def submit_question():
    """Callback when Enter is pressed in text_input."""
    question = st.session_state.new_question.strip()
    if not question:
        st.warning("Please enter a question.")
        return

    if st.session_state.pipeline is None:
        st.error("Please run the RAG pipeline first!")
        return

    # Combine previous Q&A as context
    context = ""
    for qa in st.session_state.history:
        context += f"Q: {qa['question']}\nA: {qa['answer']}\n\n"

    # Get answer from pipeline
    answer = st.session_state.pipeline.query(question, context=context)

    # Add Q&A to history
    st.session_state.history.append({"question": question, "answer": answer})

    # Clear the input
    st.session_state.new_question = ""


def main():
    st.title("Research Paper RAG Chat")

    os.makedirs("data/raw_papers", exist_ok=True)

    # Initialize session state
    if "history" not in st.session_state:
        st.session_state.history = []
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None
    if "file_path" not in st.session_state:
        st.session_state.file_path = None
    if "new_question" not in st.session_state:
        st.session_state.new_question = ""

    # --- Upload PDF ---
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded_file is not None:
        st.session_state.file_path = os.path.join("data/raw_papers", uploaded_file.name)
        uploaded_file.seek(0)
        with open(st.session_state.file_path, "wb") as f:
            f.write(uploaded_file.read())
        st.success(f"Uploaded {uploaded_file.name}. Click 'Run RAG Pipeline' to process it.")

    # --- Parser & model config ---
    parser_choice = st.selectbox("Select Parser", ["pypdf", "pymupdf", "unstructured"])
    embedding_choice = st.selectbox("Select Embedding Model", ["all-MiniLM-L6-v2", "E5-small", "BGE-small"])
    llm_choice = st.selectbox("Select GPT Model", ["gpt-3.5-turbo", "gpt-4-turbo"])
    chunk_size_choice = st.number_input("Chunk Size", min_value=100, max_value=5000, value=500, step=50)
    chunk_overlap_choice = st.number_input("Chunk Overlap", min_value=0, max_value=500, value=50, step=10)

    # --- Run RAG Pipeline button ---
    if st.button("Run RAG Pipeline"):
        if st.session_state.file_path is None:
            st.error("Please upload a PDF first!")
        else:
            config = {
                "llm": llm_choice,
                "parser": parser_choice,
                "embedding_model": embedding_choice,
                "vector_store": CONFIG["vector_store"],
                "chunk_size": chunk_size_choice,
                "chunk_overlap": chunk_overlap_choice
            }
            st.session_state.pipeline = RAGPipeline(config)
            st.session_state.pipeline.run(st.session_state.file_path)
            st.success("RAG Pipeline completed! You can now ask questions below.")

    # --- Display previous chat history ---
    for chat in st.session_state.history:
        st.markdown(f"**You:** {chat['question']}")
        st.markdown(f"**Bot:** {chat['answer']}")
        st.markdown("---")

    # --- Question input at the bottom ---
    st.text_input(
        "Ask a question about the uploaded paper",
        key="new_question",
        placeholder="Type your question and press Enter",
        on_change=submit_question  # This ensures Enter submits
    )


if __name__ == "__main__":
    main()
