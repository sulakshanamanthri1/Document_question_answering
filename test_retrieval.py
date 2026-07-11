from retrieval import retrieve_documents

query = input("Ask your question: ")

docs = retrieve_documents(query)

print("\nRetrieved Chunks\n")

for i, doc in enumerate(docs, start=1):

    print("=" * 70)

    print("Chunk", i)

    print(doc.page_content)