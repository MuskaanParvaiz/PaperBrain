import os
import shutil
import uuid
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
def process_uploaded_pdfs(pdf_paths):
    documents = []
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(pdf_path)
        loaded_docs = loader.load()
        print(f"Loaded {len(loaded_docs)} pages from {pdf_path}")
        documents.extend(loaded_docs)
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

# -------------------- Terminal App --------------------

def main():
    print("📄 PDF Question Answering (RAG + Groq) - Terminal Version")

    # Ask user for PDF paths
    pdf_paths = input("Enter PDF file paths separated by commas: ").split(",")
    pdf_paths = [p.strip() for p in pdf_paths if p.strip()]

    if not pdf_paths:
        print("❌ No PDFs provided. Exiting.")
        return

    print("Processing PDFs...")
    docs = process_uploaded_pdfs(pdf_paths)
    if len(docs) == 0:
        print("❌ No text could be extracted from uploaded PDFs.")
        return

    vectorstore = create_vectorstore(docs)
    qa, retriever = build_qa(vectorstore)

    print("\n✅ PDFs uploaded and indexed!")
    print("Ask questions about your PDFs. Type 'exit' or 'quit' to end the session.\n")

    # Loop for user questions
    while True:
        query = input("Your question: ").strip()
        if query.lower() in ["exit", "quit"]:
            print("👋 Session ended.")
            break

        try:
            retrieved_docs = retriever.get_relevant_documents(query)
            print(f"\nRetrieved {len(retrieved_docs)} relevant chunks.")
            for i, d in enumerate(retrieved_docs[:3]):
                print(f"Chunk {i+1}: {d.page_content[:200]}...\n")

            answer = qa.run(query)
            print("**Answer:**", answer, "\n")
        except Exception as e:
            print(f"⚠️ Error querying Groq: {e}")

if __name__ == "__main__":
    main()
