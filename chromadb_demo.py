
import chromadb
import ollama

# Step 1: Create ChromaDB client
client = chromadb.Client()

# Step 2: Create collection
collection = client.create_collection(name="docs")

# Step 3: Store document
doc = "Ollama is used to run local LLMs."

# Step 4: Generate embedding
embedding = ollama.embed(
    model="nomic-embed-text",
    input=doc
)["embeddings"][0]

# Step 5: Add document and embedding
collection.add(
    documents=[doc],
    embeddings=[embedding],
    ids=["1"]
)

# Step 6: Convert query into embedding
query_embedding = ollama.embed(
    model="nomic-embed-text",
    input="What runs local AI models?"
)["embeddings"][0]

# Step 7: Search similar document
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=1
)

# Step 8: Print results
print(results)
