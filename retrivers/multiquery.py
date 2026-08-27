from langchain_core.documents import Document 
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings 
from langchain_classic. retrievers. multi_query import MultiQueryRetriever
from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv

load_dotenv()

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
retriever=vectorstore.as_retriever()
llm=ChatMistralAI(model="mistral-small-latest")
MultiQueryRetriever=MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=llm
)

query="what is gradient descent?"
docs=MultiQueryRetriever.invoke(query)
print("\nRetrived Documents:\n")


for docs in docs:
    print(docs.page_content)






















