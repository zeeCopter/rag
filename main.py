from dotenv import load_dotenv
load_dotenv()

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

embedding_model = OpenAIEmbeddings()

vector_store = Chroma(
    persist_directory = "chroma_db",
    embedding_function = embedding_model
)

retriever = vector_store.as_retriever(
    search_type = "mmr",
    search_krwgs = {
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5 
    }
)

llm = ChatMistralAI(model = "mistral-small-2603")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", """
         You are a helpful AI assistant.
         Only use provided context to answer the question.
         If answer is not present in the context, 
         say, : "I couldn't find the answer in provided document."
         """),
        ("human", """
         Context: {context}
         Question: {question}
         """)
    ]
)

print("Rag system created.")
print("Press 0 to exit")

while True:
    query = input("You : ")
    
    if query == "0":
        break
    
    docs = retriever.invoke(query)
    
    context = "\n\n".join(
        [
            doc.page_content for doc in docs
        ]
    )
    
    final_prompt = prompt.invoke(
        {
            "context": context,
            "question": query
        }
    )
    
    response = llm.invoke(final_prompt)
    print(f"\n AI : {response.content}")