# 📄 AI Document Summarizer & Question Answering (Local RAG)

A Flask-based **local Retrieval-Augmented Generation (RAG) app** that lets you:

- 📤 Upload PDFs or text files  
- ❓ Ask questions about the document  
- 📝 Summarize the content  

This works **completely offline** using HuggingFace models.  
No API keys required ✅

---

## 🚀 Features
- Local embeddings with `sentence-transformers/all-MiniLM-L6-v2`
- Local LLM (`google/flan-t5-small`) for answering and summarization
- Stores documents in a persistent **ChromaDB** database
- Simple, clean web UI with Flask

---

## 📂 Project Structure
ai-doc-summarizer/
│── app.py # Flask web app
│── rag_pipeline.py # RAG pipeline (embedding, retrieval, LLM)
│── requirements.txt # Python dependencies
│── README.md # Documentation
│
├── templates/
│ └── index.html # Frontend UI
│
├── uploads/ # Uploaded files (user PDFs)
├── chroma_db/ # Vector database storage
└── .gitignore


---

## ⚙️ Installation

### 1. Clone the repo
```bash
git clone https://github.com/YOUR-USERNAME/ai-doc-summarizer.git
cd ai-doc-summarizer

2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # On Linux/Mac
.venv\Scripts\activate      # On Windows

3. Install dependencies
pip install -r requirements.txt

▶️ Run the App
python app.py


Then open http://127.0.0.1:5000
 in your browser 🎉

🖥️ Usage

Upload a PDF/Text file

Click Ask to ask questions

Click Summarize to get a summary

📦 Requirements

See requirements.txt:

flask
langchain
langchain-community
langchain-chroma
chromadb
sentence-transformers
transformers
pypdf


🌟 Future Improvements

Better UI with React/Vue

Support for larger models via GPU

Multi-document summarization


✨ Example Questions to Try

After uploading a research paper:

"What is the main contribution of this paper?"

"Summarize the methodology in 3 bullet points."

"What are the key findings?"