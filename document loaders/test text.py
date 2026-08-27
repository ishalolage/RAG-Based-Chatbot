# #using text loader in document loader
# from langchain_community.document_loaders import TextLoader
# data=TextLoader("document loaders/notes.txt")
# docs=data.load()
# print(docs[0])     #(len(docs)) is 1



# #for text splitter
# from langchain_community.document_loaders import TextLoader
# from langchain_text_splitters import CharacterTextSplitter

# splitter=CharacterTextSplitter(
#     separator="",
#     chunk_size=10,
#     chunk_overlap=1
# )

# data=TextLoader("document loaders/notes.txt")

# docs=data.load()

# chunks=splitter.split_documents(docs)

# # print(len(chunks))    #lenght is 1 depend on the data in notes.txt
# # print(chunks )

# for i in chunks:
#     print(i.page_content)





#token based splitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter

data=PyPDFLoader("document loaders/1.LLM Report.pdf")
docs=data.load()
splitter=TokenTextSplitter(
    chunk_size=100,
    chunk_overlap=10
)
chunks=splitter.split_documents(docs)
# print(len(chunks))
print(chunks[0].page_content)



#sematic splitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
data=PyPDFLoader("document loaders/1.LLM Report.pdf")

docs=data.load()
splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=10
)























