from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator = "",
    chunk_size = 10,
    chunk_overlap = 1,
)

loader = TextLoader("document_loaders/doc.txt")
docs = loader.load()

chunks = splitter.split_documents(docs)

for i in chunks:
    print(f"\n{i}")