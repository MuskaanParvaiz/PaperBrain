import os
import glob
import streamlit as st
from dotenv import load_dotenv

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

# Groq LLM
from langchain_groq import ChatGroq
from chromadb.config import Settings  # ✅ Fix tenant issue

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Initialize embeddings model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Step 1: Load PDFs
def load_pdfs(pdf_folder="data/pdfs/"):
    pdf_files = glob.glob(os.path.join(pdf_folder, "*.pdf"))
    documents = []
    for pdf in pdf_files:
        loader = PyPDFLoader(pdf)
        documents.extend(loader.load())
    return documents

# Step 2: Create vectorstore with tenant fix
def create_vectorstore(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)

    client_settings = Settings(
        anonymized_telemetry=False,
        is_persistent=True,
        persist_directory="chroma_db"
    )

    vectorstore = Chroma.from_documents(
        splits,
        embeddings,
        collection_name="pdf_collection",   # 👈 avoid default_tenant issue
        client_settings=client_settings
    )
    return vectorstore

# Step 3: Build RAG pipeline
def build_qa(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    prompt_template = """
    You are an assistant answering questions based ONLY on the given context.
    If the answer is not in the context, say "I don’t know based on the PDF."

    Context: {context}
    Question: {question}

    Answer:
    """
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    # ✅ Updated to working Groq model
    llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama-3.1-8b-instant")

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt}
    )
    return qa

# 🚀 Streamlit UI
def main():
    st.set_page_config(page_title="PDF RAG with Groq", layout="wide")
    st.title("📄 PDF Question Answering (RAG + Groq)")

    # Sidebar - load PDFs
    if st.sidebar.button("Load PDFs"):
        # ⚠️ Delete old DB before creating new
        if os.path.exists("chroma_db"):
            import shutil
            shutil.rmtree("chroma_db")

        st.session_state.docs = load_pdfs()
        st.session_state.vectorstore = create_vectorstore(st.session_state.docs)
        st.sidebar.success("✅ PDFs loaded and indexed!")

    # Chat interface
    query = st.text_input("Ask a question about your PDFs:")

    if query and "vectorstore" in st.session_state:
        qa = build_qa(st.session_state.vectorstore)
        answer = qa.run(query)
        st.write("**Answer:** ", answer)
    elif query:
        st.warning("⚠️ Please load PDFs first using the sidebar.")

if __name__ == "__main__":
    main()
