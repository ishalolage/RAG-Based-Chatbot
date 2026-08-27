from langchain_community.document_loaders import PyPDFLoader
data=PyPDFLoader("document loaders/1.LLM Report.pdf")
docs=data.load()
print(docs[1])




