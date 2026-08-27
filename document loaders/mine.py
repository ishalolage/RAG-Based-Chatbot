# load pdf
# split into chunks 
# create embeddings
# store into chroma


from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

from dotenv import load_dotenv
load_dotenv()

data=PyPDFLoader("document loaders/1.LLM Report.pdf")
docs=data.load()
splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=10
)

chunks=splitter.split_documents(docs)

embedding_model=MistralAIEmbeddings()

vectorstore=Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma-db"
)




retriever = vectorstore. as_retriever(
    search_type = "similarity",
    search_kwargs = { "k": 4 }
)


llm = ChatMistralAI(model="mistral-small-2506")

prompt=ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """"you are a helpful AI assistant.
            use only the provided context to answer the question.

            if answer is not present in the context,
            say: "i could not find answer in the document."
            """
        ),
        (
            "human",
            """context:
            {context}

            Question:
            {question}
            """
        )
    ]
)


print("Rag system created")

print("press 0 to exit")

while True:
    query=input("you: ")
    if query =="0":
        break

    docs=retriever.invoke(query)
    context="\n\n".join(
        [doc.page_content for doc in docs]
    )
    final_prompt=prompt.invoke({
        "context":context,
        "question":query
    })
    response=llm.invoke(final_prompt)

    print(f"\n AI:{response.content} ")









