import os
import shutil
import uuid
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

# -------------------- Functions --------------------

# Process uploaded PDFs
def process_uploaded_pdfs(uploaded_files):
    documents = []
    for uploaded_file in uploaded_files:
        temp_name = f"{uuid.uuid4()}.pdf"
        with open(temp_name, "wb") as f:
            f.write(uploaded_file.getbuffer())
        loader = PyPDFLoader(temp_name)
        loaded_docs = loader.load()
        print(f"Loaded {len(loaded_docs)} pages from {uploaded_file.name}")
        documents.extend(loaded_docs)
        os.remove(temp_name)
    print(f"Total documents loaded: {len(documents)}")
    return documents

# Create fresh vectorstore
def create_vectorstore(documents):
    if os.path.exists("chroma_db"):
        shutil.rmtree("chroma_db")
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    splits = text_splitter.split_documents(documents)
    print(f"Total chunks created: {len(splits)}")
    
    vectorstore = Chroma.from_documents(splits, embeddings, persist_directory="chroma_db")
    print(f"Vectorstore created with {vectorstore._collection.count()} embeddings")
    return vectorstore

# Build QA chain
def build_qa(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    prompt_template = """
You are an expert AI assistant helping users understand a research paper or system.
Only answer questions based on the given context. If the answer cannot be found in the context, say:
"I don’t know based on the PDF."

When answering, try to cover (if relevant to the question) the following components:

1. Document Preprocessing – how the documents were prepared or processed
2. Retrieval System – how information is retrieved from documents
3. Answer Generation – how answers are formed using a language model
4. Source Attribution – how the answer relates to specific parts of the documents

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
    return qa, retriever

# -------------------- Streamlit UI --------------------

def main():
    st.set_page_config(page_title="PDF RAG with Groq", layout="wide")
    st.title("📄 PDF Question Answering (RAG + Groq)")

    uploaded_files = st.sidebar.file_uploader(
        "Upload PDF(s)", type="pdf", accept_multiple_files=True
    )

    if uploaded_files and st.sidebar.button("Process PDFs"):
        with st.spinner("Processing PDFs..."):
            st.session_state.docs = process_uploaded_pdfs(uploaded_files)
            if len(st.session_state.docs) == 0:
                st.sidebar.error("❌ No text could be extracted from uploaded PDFs.")
                return
            st.session_state.vectorstore = create_vectorstore(st.session_state.docs)
        st.sidebar.success("✅ PDFs uploaded and indexed!")

    query = st.text_input("Ask a question about your PDFs:")

    if query:
        if "vectorstore" in st.session_state:
            try:
                qa, retriever = build_qa(st.session_state.vectorstore)
                
                # Debug: check retrieved chunks
                retrieved_docs = retriever.get_relevant_documents(query)
                st.write(f"Retrieved {len(retrieved_docs)} relevant chunks.")
                for i, d in enumerate(retrieved_docs[:3]):
                    st.write(f"Chunk {i+1}: {d.page_content[:200]}...")

                answer = qa.run(query)
                st.write("**Answer:**", answer)
            except Exception as e:
                st.error(f"Error querying Groq: {e}")
        else:
            st.warning("⚠️ Please upload and process PDFs first using the sidebar.")

if __name__ == "__main__":
    main()
