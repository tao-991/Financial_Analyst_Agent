# This script acts as your ETL (Extract, Transform, Load) pipeline. It reads the PDF, chunks it into small pieces, turns them into numbers (embeddings), and saves them.
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from openai import embeddings
from openai import OpenAI

#Load API Keys
load_dotenv()
print(os.environ.get("OPENAI_API_BASE"))

# Configurations
PDF_PATH = "data/NASDAQ_AAPL_2024.pdf"
DB_PATH = "./chroma_db"


def ingest_documents():
    print(f"Loading PDF from {PDF_PATH}...")
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages.")

    #Split text in to chunks (AI cannot read whole books at once!)
    # We use overlap to ensure context isn't lost between chunks
    test_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = test_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} text chunks.")

    # EXTRACT TEXT CONTENT (Fix is here)
    # Create a list of strings from the Document objects
    chunk_texts = [chunk.page_content for chunk in chunks]

    #Initialize Embeddings (Turn text into vector numbers)
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    #Create and persist the Vector Database
    print("Creating Vector Database...")
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_PATH,
    )
    print("Ingestion complete! Database saved to ./chroma_db")


if __name__ == "__main__":
    ingest_documents()