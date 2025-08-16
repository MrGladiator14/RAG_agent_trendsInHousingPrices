from dotenv import load_dotenv
import os
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

load_dotenv()

def generate_and_persist_embeddings():
    """
    Loads data from a PDF, splits it into chunks, generates embeddings,
    and persists them to a ChromaDB vector store.
    """
    # --- Configuration ---
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
    )

    pdf_path = "./resources/Trends_in_NYC_Housing_Price_Appreciation.pdf"
    persist_directory = r"C:\Developer\Codebase\RAG_agent\resources"
    collection_name = "nyc_house_prices"

    # --- Data Loading and Processing ---
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    print(f"Loading PDF from: {pdf_path}")
    pdf_loader = PyPDFLoader(pdf_path)

    try:
        pages = pdf_loader.load()
        print(f"PDF has been loaded and has {len(pages)} pages")
    except Exception as e:
        print(f"Error loading PDF: {e}")
        raise

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

    print("Splitting documents into chunks...")
    pages_split = text_splitter.split_documents(pages)
    print(f"Created {len(pages_split)} document chunks.")

    if not os.path.exists(persist_directory):
        os.makedirs(persist_directory)

    # --- Create and Persist Vector Store ---
    print(f"Creating and persisting vector store to: {persist_directory}")
    try:
        Chroma.from_documents(
            documents=pages_split,
            embedding=embeddings,
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
        print(f"Successfully created ChromaDB vector store in '{collection_name}' collection!")
    except Exception as e:
        print(f"Error setting up ChromaDB: {str(e)}")
        raise

if __name__ == "__main__":
    generate_and_persist_embeddings()