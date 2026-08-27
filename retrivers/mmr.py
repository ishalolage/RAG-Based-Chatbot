from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings



docs=[
    Document (page_content="Gradient descent is an optimization algorithm used in machine learning"),
    Document (page_content="Gradient descent minimizes the loss function."),
    Document (page_content="Gradient descent is an optimization that minimizes the loss function"),
    Document (page_content="Neural networks use gradient descent for training."),
    Document (page_content="Support Vector Machines are supervised learning algorithms")
]

embeddings=HuggingFaceEmbeddings()

vectorstore= Chroma.from_documents(
    documents=docs,
    embedding=HuggingFaceEmbeddings()

)


similarity_retriever=vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3}
)
print("----similarity search results---")
similarity_docs=similarity_retriever.invoke("what is gradient descent")
for d in similarity_docs:
    print(d.page_content)

mmr_retriever=vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k":3}
)

print("----MMR results---")
mmr_docs=mmr_retriever.invoke("what is gradient descent")
for d in mmr_docs:
    print(d.page_content)














