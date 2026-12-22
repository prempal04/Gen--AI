from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from dotenv import load_dotenv
from google import genai
from google.genai import types
import os
import ast

# Load the Gemini API key from the local .env file.
load_dotenv()
apikey = os.environ["GEMINI_API_KEY"]


# Initialize the Gemini client used for query expansion and answer generation.
client = genai.Client(api_key=apikey)

# ---------------------------------------------------------------------------
# 1. Load the source PDF and split it into smaller, searchable chunks.
# ---------------------------------------------------------------------------
pdf_path = Path(__file__).parent / "nodejs.pdf"
loader = PyPDFLoader(pdf_path)
docs = loader.load()

# Overlap neighboring chunks so information near a chunk boundary is not lost.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
split_docs = text_splitter.split_documents(documents=docs)

# ---------------------------------------------------------------------------
# 2. Configure Gemini embeddings for the document and query vectors.
# ---------------------------------------------------------------------------
embedder = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    api_key=os.environ["GEMINI_API_KEY"]
)

# Run this block only once to populate a new Qdrant collection.
# vector_store = QdrantVectorStore.from_documents(
#     documents=split_docs,
#     embedding=embedder,
#     url="http://localhost:6333",
#     collection_name="learning_node_js",
# )
# vector_store.add_documents(documents=split_docs)

# Connect to the already populated collection for retrieval.
retriever = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning_node_js",
    embedding=embedder,
)

print("📄 PDF Ingestion Complete!\n")

# ---------------------------------------------------------------------------
# 3. Read the original question from the user.
# ---------------------------------------------------------------------------
user_query = input("Ask a question about Node.js: ")

# ---------------------------------------------------------------------------
# 4. Ask Gemini to create three semantically different search queries.
# This fan-out increases the chance of retrieving useful context.
# ---------------------------------------------------------------------------
augmentation_prompt = f"""Generate 3 semantically different variations of this question for better retrieval:
"{user_query}"
Only return a Python list of 3 strings.

Example: ["hi", "hello", "how are you"]
"""


# Generate the query variations from the original question.
query_expansion = client.models.generate_content(
    model="gemini-helium",
    contents=augmentation_prompt,
)

# ---------------------------------------------------------------------------
# 5. Parse Gemini's text response into an actual Python list.
# ---------------------------------------------------------------------------
if query_expansion.text is None:
    raise RuntimeError("The query expansion model returned no text response.")

# Backticks are removed because models sometimes wrap list output in code fences.
raw_response = query_expansion.text.replace("`", "")
similar_queries = ast.literal_eval(raw_response)

print("🔍 Expanded Queries:\n", similar_queries)

# ---------------------------------------------------------------------------
# 6. Retrieve matching document chunks for every expanded query.
# ---------------------------------------------------------------------------
all_relevant_docs = []
for q in similar_queries:
    docs = retriever.similarity_search(query=q, k=3)
    all_relevant_docs.extend(docs)

# ---------------------------------------------------------------------------
# 7. Remove duplicate chunks before combining the remaining context.
# ---------------------------------------------------------------------------
unique_docs = list({doc.page_content: doc for doc in all_relevant_docs}.values())
context = "\n\n".join(doc.page_content for doc in unique_docs)

# ---------------------------------------------------------------------------
# 8. Ask Gemini to answer the original question using the retrieved context.
# ---------------------------------------------------------------------------
response = client.models.generate_content(
    model="gemini-helium",
    contents=f"Context:\n{context}\n\nQuestion: {user_query}",
    config=types.GenerateContentConfig(
        system_instruction="You are a helpful assistant knowledgeable in Node.js."
    ),
)

# ---------------------------------------------------------------------------
# 9. Check for an empty response and print a cleaned, readable answer.
# ---------------------------------------------------------------------------
if response.text is None:
    raise RuntimeError("The answer model returned no text response.")

answer = response.text.replace("*", "").replace("`", "").replace("#", "")
print("\n💡 Answer:\n", answer)
