from dotenv import load_dotenv
import tempfile
import os

import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

# =========================
# LOAD ENV VARIABLES
# =========================

load_dotenv()

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 DocuMind AI")
st.write("Upload a PDF document and start asking questions.")

# =========================
# SESSION STATE
# =========================

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# =========================
# FILE UPLOAD
# =========================

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type="pdf"
)

# =========================
# PROCESS PDF
# =========================

if uploaded_file is not None:

    with st.spinner("Processing PDF..."):

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            temp_pdf_path = tmp_file.name

        # =========================
        # LOAD PDF
        # =========================

        loader = PyPDFLoader(temp_pdf_path)
        docs = loader.load()

        # =========================
        # SPLIT DOCUMENTS
        # =========================

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=120,
            separators=["\n\n", "\n", ".", " ", ""]
        )

        chunks = splitter.split_documents(docs)

        # =========================
        # ADD PREFIX FOR NOMIC
        # =========================

        for chunk in chunks:
            chunk.page_content = (
                "search_document: " + chunk.page_content
            )

        # =========================
        # EMBEDDING MODEL
        # =========================

        embedding_model = HuggingFaceEmbeddings(
            model_name="nomic-ai/nomic-embed-text-v1",
            model_kwargs={
                "trust_remote_code": True
            }
        )

        # =========================
        # CREATE VECTOR STORE
        # =========================

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory="chroma_db"
        )

        st.session_state.vectorstore = vectorstore

        st.success("PDF processed successfully!")

        # Delete temp file
        os.remove(temp_pdf_path)

# =========================
# CHAT SECTION
# =========================

if st.session_state.vectorstore is not None:

    # =========================
    # RETRIEVER
    # =========================

    retriever = st.session_state.vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )

    # =========================
    # LLM
    # =========================

    llm = ChatMistralAI(
        model="mistral-small-2603"
    )

    # =========================
    # PROMPT
    # =========================

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
            ),

            (
                "human",
                """Context:
{context}

Question:
{question}
"""
            )
        ]
    )

    st.divider()

    query = st.chat_input("Ask something about the book...")

    if query:

        with st.chat_message("user"):
            st.write(query)

        with st.spinner("Thinking..."):

            # IMPORTANT FOR NOMIC
            query_with_prefix = "search_query: " + query

            docs = retriever.invoke(query_with_prefix)

            context = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            final_prompt = prompt.invoke({
                "context": context,
                "question": query
            })

            response = llm.invoke(final_prompt)

        with st.chat_message("assistant"):
            st.write(response.content)