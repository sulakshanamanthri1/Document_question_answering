from ingestion import load_documents
from chunking import split_documents
from retrieval import create_vector_store

print("Loading Documents...")

documents = load_documents()

print("Splitting Documents...")

chunks = split_documents(documents)

print("Creating Vector Database...")

create_vector_store(chunks)

print("Completed Successfully!")