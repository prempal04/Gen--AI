from pathlib import Path
from collections import Counter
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

# 1. Load and split PDF
pdf_path = Path(__file__).parent / "nodejs.pdf"
loader = PyPDFLoader(pdf_path)
docs = loader.load()

# Split document into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
split_docs = text_splitter.split_documents(documents=docs)

# 2. Create a Gemini embedder
embedder = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    api_key=apikey,
)

# Only run the below once  to insert data into Qdrant , for frst time only
# vector_store = QdrantVectorStore.from_documents(
#     documents=split_docs,
#     embedding=embedder,
#     url="http://localhost:6333",
#     collection_name="learning_node_js",
# )
# vector_store.add_documents(documents=split_docs)

# Connect to existing Qdrant vector store
retriever = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning_node_js",
    embedding=embedder,
)

print("📄 PDF Ingestion Complete!\n")

# 3. Take user question
user_query = input("Ask a question about Node.js: ")

# 4. Query Expansion Prompt
augmentation_prompt = f"""Generate 3 semantically different variations of this question for better retrieval:
"{user_query}"
Only return a Python list of 3 strings.

Example: ["hi", "hello", "how are you"]
"""

# Call Gemini to expand the original query.
query_expansion = client.models.generate_content(
    model="gemini-helium",
    contents=augmentation_prompt,
)

# 5. Parse string output to actual Python list
if query_expansion.text is None:
    raise RuntimeError("The query expansion model returned no text response.")

raw_response = query_expansion.text.replace("`", "")
similar_queries = ast.literal_eval(raw_response)

print("🔍 Expanded Queries:\n", similar_queries)

# 6. Search for relevant docs for each variation
all_relevant_docs = []

for q in similar_queries:
    docs = retriever.similarity_search(query=q, k=3)
    all_relevant_docs.extend(docs)

# 7. finding top ranked doc with most occurance
pages_frequencies = Counter(doc.metadata['page'] for doc in all_relevant_docs)
print("\n",pages_frequencies)

page_freq=0
page_num=0
top_ranked_doc=[]

for page, count in pages_frequencies.items():
    if(count>page_freq):
        page_freq=count
        page_num=page

print("page",page_num,"\n"+"page freq",page_freq)

for d in all_relevant_docs:
    if(page_num == d.metadata['page']):
        top_ranked_doc.append(d)

unique_docs = list({doc.page_content: doc for doc in top_ranked_doc}.values())
context = "\n\n".join(doc.page_content for doc in unique_docs)

# 8. Send the selected context to Gemini for final answer generation.
response = client.models.generate_content(
    model="gemini-helium",
    contents=f"Context:\n{context}\n\nQuestion: {user_query}",
    config=types.GenerateContentConfig(
        system_instruction="You are a helpful assistant knowledgeable in Node.js."
    ),
)

# 9. Display response
if response.text is None:
    raise RuntimeError("The answer model returned no text response.")

answer = response.text.replace("*", "").replace("`", "").replace("#", "")
print("\n💡 Answer:\n", answer)
