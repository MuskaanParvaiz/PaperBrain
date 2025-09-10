import os
import streamlit as st
from dotenv import load_dotenv


# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Initialize embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# Function: Process uploaded PDFs
def process_uploaded_pdfs(uploaded_files):
    documents = []
    for uploaded_file in uploaded_files:
        # Save temporarily
        with open(uploaded_file.name, "wb") as f:
            f.write(uploaded_file.getbuffer())
        loader = PyPDFLoader(uploaded_file.name)
        documents.extend(loader.load())
        os.remove(uploaded_file.name)  # cleanup after processing
    return documents


# Create vectorstore
def create_vectorstore(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)
    vectorstore = Chroma.from_documents(splits, embeddings, persist_directory="chroma_db")
    return vectorstore


# Build RAG pipeline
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

    llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama-3.3-70b-versatile")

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

    # Sidebar - Upload PDFs
    uploaded_files = st.sidebar.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)

    if uploaded_files and st.sidebar.button("Process PDFs"):
        st.session_state.docs = process_uploaded_pdfs(uploaded_files)
        st.session_state.vectorstore = create_vectorstore(st.session_state.docs)
        st.sidebar.success("✅ PDFs uploaded and indexed!")

    # Chat interface
    query = st.text_input("Ask a question about your PDFs:")

    if query and "vectorstore" in st.session_state:
        qa = build_qa(st.session_state.vectorstore)
        answer = qa.run(query)
        st.write("**Answer:** ", answer)
    elif query:
        st.warning("⚠️ Please upload and process PDFs first using the sidebar.")


if __name__ == "__main__":
    main()
