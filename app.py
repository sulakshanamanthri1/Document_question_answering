import os
import streamlit as st
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader

from chunking import split_documents
from retrieval import create_vector_store, retrieve_documents

st.set_page_config(page_title="Document QA System", page_icon="📄")

st.title("📄 Document Question Answering System")

# Initialize LLM
llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

# Upload PDF
uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)

# Process PDF
if uploaded_file is not None:

    os.makedirs("temp", exist_ok=True)

    pdf_path = os.path.join("temp", uploaded_file.name)

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner("Processing PDF..."):

        loader = PyPDFLoader(pdf_path)
        docs = loader.load()

        chunks = split_documents(docs)

        create_vector_store(chunks)

    st.success("PDF processed successfully!")

    question = st.text_input("Ask a question")

    if st.button("Get Answer"):

        docs = retrieve_documents(question)

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        prompt = f"""
Answer only using the context below.

Context:
{context}

Question:
{question}
"""

        response = llm.invoke(prompt)

        st.subheader("Answer")

        st.write(response.content)

        with st.expander("Retrieved Chunks"):

            for i, doc in enumerate(docs):

                st.write(f"### Chunk {i+1}")

                st.write(doc.page_content)

                st.divider()