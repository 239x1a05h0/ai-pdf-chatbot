
# AI-Powered PDF Chatbot

An intelligent PDF question-answering chatbot that uses Large Language Models (LLMs) and Retrieval-Augmented Generation (RAG) to generate document-grounded responses.

## Features

- PDF document uploading and text extraction
- Text chunking using LangChain
- Semantic embeddings using Sentence Transformers
- FAISS vector database for similarity search
- Gemini LLM integration
- Prompt engineering and context engineering
- Interactive Streamlit interface

## Technology Stack

- Python
- Streamlit
- LangChain
- Google Gemini
- FAISS
- Sentence Transformers
- PyPDF
- Python-dotenv

## Architecture

PDF Upload → Text Extraction → Text Chunking → Embeddings
→ FAISS Vector Store → Relevant Context Retrieval
→ Prompt Construction → Gemini LLM → Generated Answer

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/ai-pdf-chatbot.git
cd ai-pdf-chatbot
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file and add your Gemini API key:

```env
GOOGLE_API_KEY=your_api_key
```

## Run the Application

```bash
streamlit run app.py
```

## LLM Techniques Used

- Retrieval-Augmented Generation (RAG)
- Prompt Engineering
- Context Engineering
- Semantic Similarity Search
- Document-grounded Answer Generation

## Use Cases

- Research paper analysis
- Educational document assistance
- Resume analysis
- Document question answering
- Knowledge extraction from PDFs
