import os
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path
from google import genai
from google.genai import types
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore


user_query = input("Ask a question about the PDF: ").strip()
if not user_query:
    raise ValueError("The question cannot be empty.")

# DOCUMENT LOADER

pdf_path = Path(__file__).parent/ "nodejs.pdf"

loader = PyPDFLoader(file_path=pdf_path)
docs = loader.load()

# print(docs) prints out the content of the PDF file as a list of Document objects. here docs is an instance of list[Document]

# TEXT SPLITTER

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
split_docs = text_splitter.split_documents(documents=docs)

print("docs", len(docs))
print("split_docs", len(split_docs))

# EMBEDDING

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    api_key=os.environ["GEMINI_API_KEY"]
)

# VECTOR STORE

# vector_store = QdrantVectorStore.from_documents(
#     documents=[],
#     url="http://localhost:6333",
#     collection_name="learning_langchain",
#     embedding=embeddings
# )

# vector_store.add_documents(documents=split_docs)

# RETRIEVAL

retriever = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning_langchain",
    embedding=embeddings
)

relevant_chunks = retriever.similarity_search(
    query=user_query
)

page_context = []
for chunk in relevant_chunks:
    page_number = chunk.metadata.get("page", "unknown")
    page_content = chunk.page_content
    page_context.append(
        f"Page number: {page_number}\nPage content:\n{page_content}"
    )

context = "\n\n".join(page_context)

SYSTEM_PROMPT = f"""
You are a helpful AI assistant who responds based on the provided context. Answer the user's question using the relevant page content below. If the answer is not contained in the context, respond with "I don't know". Do not make up an answer. Be concise and to the point.

Context:
{context}

"""

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=user_query,
    config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
)

if response.text is None:
    raise RuntimeError("The model returned no text response.")

print(response.text)