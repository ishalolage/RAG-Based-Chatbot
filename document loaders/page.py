from langchain_community.document_loaders import WebBaseLoader

url="https://www.apple.com/in/mac/compare/?modelList=MacBook-Pro-14-M4,MacBook-Air-M2"

data=WebBaseLoader(url)
docs=data.load()
print(len(docs))    #len is 1

print(docs[0].page_content)





