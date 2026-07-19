from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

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
# LOAD CHROMA DB
# =========================

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

# =========================
# RETRIEVER
# =========================

retriever = vectorstore.as_retriever(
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
# PROMPT TEMPLATE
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

print("RAG System Created Successfully")
print("Press 0 to exit")

# =========================
# CHAT LOOP
# =========================

while True:

    query = input("\nYou: ")

    if query == "0":
        break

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

    print(f"\nAI: {response.content}")