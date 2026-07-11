import os
from langchain_community.vectorstores import FAISS
from embeddings import get_embedding_model


DB_PATH = "faiss_db"


def create_vector_store(chunks):

    embedding = get_embedding_model()

    vector_store = FAISS.from_documents(
        chunks,
        embedding
    )

    vector_store.save_local(DB_PATH)

    print("Vector Database Created Successfully!")

    return vector_store


def load_vector_store():

    embedding = get_embedding_model()

    vector_store = FAISS.load_local(
        DB_PATH,
        embedding,
        allow_dangerous_deserialization=True
    )

    return vector_store


def retrieve_documents(query, k=3):

    vector_store = load_vector_store()

    docs = vector_store.similarity_search(
        query,
        k=k
    )

    return docs