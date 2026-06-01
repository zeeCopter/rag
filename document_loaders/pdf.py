from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import TokenTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyPDFLoader("document_loaders/company_policy.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 10
)

chunks = splitter.split_documents(docs)

print(len(chunks))
for i in chunks:
    print(f"\n\n{i.page_content}")