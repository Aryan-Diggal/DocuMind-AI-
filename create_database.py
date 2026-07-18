# load pdf
# split into chunks
# create embeddings
# store into chroma

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

# =========================
# LOAD PDF
# =========================

loader = PyPDFLoader(r"document loaders\Harry_Potter_2_books.pdf")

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
    chunk.page_content = "search_document: " + chunk.page_content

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

print("Chroma DB created successfully")