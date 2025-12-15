# 📚 Ask-My-Notes  
**Offline Retrieval-Augmented Generation (RAG) System for Document Q&A and Summarization**

---

## 🧠 Project Overview
**Ask-My-Notes** is an offline **Retrieval-Augmented Generation (RAG)** system designed to summarize and answer questions from academic PDF documents.

Instead of training a large language model from scratch, this project retrieves relevant document chunks using semantic search and then generates responses using a local language model.  
The entire pipeline runs **offline**, ensuring privacy and minimal resource usage, and can later be extended to API-based LLMs.

---

## 🎯 Key Features
- 📄 PDF ingestion and preprocessing  
- ✂️ Semantic text chunking  
- 🧠 Embedding generation using HuggingFace models  
- 🔍 Vector similarity search with FAISS  
- 🤖 Local LLM inference using FLAN-T5  
- 🖥️ Interactive Streamlit web interface  
- 🔌 Fully offline (no external API required)

---

## 🏗️ System Architecture
1. **Data Ingestion**
   - Loads PDF documents
   - Splits text into overlapping chunks
   - Generates embeddings
   - Stores vectors in FAISS

2. **Retriever**
   - Performs semantic similarity search
   - Fetches the most relevant document chunks

3. **Generator**
   - Uses a local FLAN-T5 model
   - Generates summaries or answers using retrieved context

---

## 📁 Project Structure
Ask-My-Notes/
│
├── app.py # Streamlit application
├── vector_store/ # FAISS index (generated after ingestion)
├── requirements.txt
└── README.md


---

## ⚙️ Tech Stack
- Python  
- LangChain  
- HuggingFace Transformers  
- FAISS  
- Sentence-Transformers  
- Streamlit  

---

## ▶️ How to Run

### 1️⃣ Create Virtual Environment
```bash
- python -m venv rag_env
- rag_env\Scripts\activate

2️⃣ Install Dependencies
- pip install -r requirements.txt

3️⃣ Run the Application

streamlit run app.py

🧪 Usage

- Upload a PDF document

- Click Generate Summary for document summarization

- Ask natural-language questions about the document content


Future Enhancements

- API-based LLM integration (OpenAI / Gemini / Claude)

- Persistent vector storage across sessions

- Multi-document support

- Metadata-based filtering

- Enhanced summarization prompts