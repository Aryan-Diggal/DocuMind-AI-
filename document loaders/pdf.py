from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader(r"document loaders\DCSR.pdf")

docs = data.load()

print(docs[10])