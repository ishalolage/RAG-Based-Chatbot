from langchain_community.retrievers import ArxivRetriever
# create retriever
retriver=ArxivRetriever(
    load_max_docs=2,     #no of pages to retrieve
    load_all_available_meta=True
)

# query arxiv
docs=retriver.invoke("large language models")
# print result
for i, doc in enumerate(docs):
    print (f"\nResult {i+1}")
    print ("Title:", doc.metadata.get ("Title"))
    print ("Authors:", doc.metadata.get("Authors"))
    print ("Summary:", doc.page_content [:500]) #print first 500 characters












