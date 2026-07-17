# 📚 DocuMind AI – Retrieval-Augmented Document Chatbot

A Retrieval-Augmented Generation (RAG) system that allows users to upload a PDF book (or document) and interactively "chat" with it. It extracts text from the document, breaks it down into chunks, converts those chunks into mathematical representations (embeddings), and stores them in a local vector database. When a user asks a question, the system finds the most relevant text chunks from the book and feeds them to a Large Language Model (LLM) to generate an accurate, context-aware answer.

## 🌟 Features
- **Upload any PDF** and start chatting immediately.
- **Powered by Mistral AI** (`mistral-small-2603`) for highly accurate text generation.
- **Nomic Embeddings** for robust document vectorization.
- **ChromaDB** local vector database for fast retrieval.
- **Streamlit Web UI** for a simple and elegant user interface.
- Includes a CLI mode (`main.py`) for console-based interaction.

## 🛠️ Setup Instructions

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd <repository-name>
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv .venv
# On Windows
.venv\Scripts\activate
# On macOS/Linux
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Setup Environment Variables
Create a `.env` file in the root of the project and add your Mistral AI API key (and Hugging Face Token if needed for specific models):
```ini
MISTRAL_API_KEY=your_mistral_api_key_here
```

### 5. Run the Application
Launch the Streamlit web interface:
```bash
streamlit run app.py
```
Or, you can use the command-line version (requires a pre-built database via `create_database.py`):
```bash
python main.py
```

## 🏗️ Architecture & Workflow

1. **Data Ingestion & Processing**: Uses `PyPDFLoader` to extract text and `RecursiveCharacterTextSplitter` to chunk the text (800 char size, 120 overlap).
2. **Embedding & Storage**: Text chunks are passed to the **Nomic embedding model** (`nomic-ai/nomic-embed-text-v1`). Specific prefixes (`search_document: `) are added for Nomic compatibility. Stored in **ChromaDB**.
3. **Retrieval**: User query is prefixed with `search_query: ` and ChromaDB performs an MMR (Maximal Marginal Relevance) search to find diverse and relevant chunks.
4. **Generation**: Retrieved chunks and the query are fed to **Mistral AI** to generate a context-aware answer, preventing hallucinations.

## 📁 Key Files
* `app.py`: The main Streamlit web application.
* `main.py`: The CLI script version.
* `create_database.py`: Standalone script to ingest a specific PDF into ChromaDB.
* `requirements.txt`: Python dependencies.

## 🤝 Contributing
Contributions, issues, and feature requests are welcome!
