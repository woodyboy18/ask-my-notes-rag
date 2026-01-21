import streamlit as st
import warnings
warnings.filterwarnings("ignore")

# -------- LangChain imports --------
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings

# -------- Ollama LLM Loader --------
from langchain_ollama import ChatOllama

# --- Page Setup ---
st.set_page_config(page_title="Ask My Notes 📚", layout="wide")
st.title("📚 Ask My Notes (RAG - LLaMA 3 via Ollama)")

# --- Load LLaMA 3 from Ollama ---
@st.cache_resource
def load_ollama_llm(model_name="llama3"):
    return ChatOllama(
        model=model_name,
        temperature=0
    )

llm = load_ollama_llm("llama3")

# --- File Upload ---
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file:
    # Save PDF temporarily
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    # Load PDF
    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    # Split into chunks
    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    texts = [chunk.page_content for chunk in chunks]

    # Create embeddings + FAISS vector store
    st.info("Creating embeddings... ⏳ (first run may take time)")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.from_texts(texts, embeddings)
    retriever = db.as_retriever(search_kwargs={"k": 3})

    # Prompt Template
    template = """
    Use the context below to answer the question or summarize.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=template
    )

    # RAG function
    def ask_rag(question):
        docs = retriever.invoke(question)
        context = "\n".join([d.page_content for d in docs])
        final_prompt = prompt.format(context=context, question=question)
        response = llm.invoke(final_prompt)
        return response.content if hasattr(response, "content") else str(response)

    st.success("✅ PDF processed successfully!")

    # --- Generate Summary ---
    if st.button("📝 Generate Summary"):
        summary = ask_rag("Give a detailed summary of this document.")
        st.subheader("📄 Document Summary")
        st.write(summary)

    # --- Ask Questions ---
    query = st.text_input("❓ Ask a question about the document:")
    if query:
        answer = ask_rag(query)
        st.subheader("Answer")
        st.write(answer)
