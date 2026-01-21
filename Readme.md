# 📚 Ask-My-Notes  
**Local Retrieval-Augmented Generation (RAG) System for Document Q&A and Summarization**

---

## 🧠 Project Overview
**Ask-My-Notes** is a fully local **Retrieval-Augmented Generation (RAG)** system designed to summarize and answer questions from academic PDF documents.

Instead of training a large language model from scratch, this project retrieves relevant document chunks using semantic vector search and then generates responses using a **locally hosted LLaMA 3 model via Ollama**.  
The entire pipeline runs **locally**, ensuring data privacy and minimal external dependencies, and can later be extended to API-based LLMs.

---

## 🎯 Key Features
- 📄 PDF ingestion and preprocessing  
- ✂️ Semantic text chunking  
- 🧠 Embedding generation using HuggingFace models  
- 🔍 Vector similarity search with FAISS  
- 🦙 Local LLaMA 3 inference via Ollama  
- 🖥️ Interactive Streamlit web interface  
- 🔐 Privacy-focused, fully local execution (no external API required)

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
   - Uses a locally hosted **LLaMA 3 model via Ollama**  
   - Generates summaries or answers using retrieved context  

---

## 📁 Project Structure
Ask-My-Notes/
│
├── app.py # Streamlit application
├── ollama_llm.py # Local LLaMA 3 loader via Ollama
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
- Ollama (LLaMA 3)  
- Streamlit  

---

## ▶️ How to Run

### 1️⃣ Install Ollama
Download and install Ollama from:  
https://ollama.com  

Verify installation:
```bash
ollama --version

2️⃣ Pull LLaMA 3 Model
ollama pull llama3.2:3b


This lightweight model is recommended for low-memory systems.

Test:

ollama run llama3.2:3b

3️⃣ Create Virtual Environment
python -m venv rag_env
rag_env\Scripts\activate

4️⃣ Install Dependencies
pip install -r requirements.txt

5️⃣ Run the Application
streamlit run app.py

🧪 Usage

Upload a PDF document

Click Generate Summary for document summarization

Ask natural-language questions about the document content

🔮 Future Enhancements

API-based LLM integration (OpenAI / Gemini / Claude)

Persistent vector storage across sessions

Multi-document support

Metadata-based filtering

Model selection UI (FLAN-T5 / LLaMA / API-based LLMs)

Enhanced summarization and citation prompts

👨‍💻 Author

Mohammad Kashif
Independent Project – Retrieval-Augmented Generation System

📜 License

This project is intended for academic and educational use.