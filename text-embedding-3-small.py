
import os
import faiss
import numpy as np
from openai import OpenAI
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter

# STEP 1: Initialize OpenRouter client

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError("OpenRouter API key not found!")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)

# STEP 2: Read document

with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

if not text.strip():
    raise ValueError("data.txt is empty!")

# STEP 3: Split document into chunks

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = splitter.split_text(text)

print("Total chunks:", len(chunks))

# STEP 4: Generate embeddings using OpenRouter

embeddings = []

for i, chunk in enumerate(chunks):

    response = client.embeddings.create(
        model="openai/text-embedding-3-small",
        input=chunk
    )

    embedding = response.data[0].embedding
    embeddings.append(embedding)

    print(f"Embedded chunk {i + 1}/{len(chunks)}")

# STEP 5: Convert embeddings to NumPy array

embedding_matrix = np.array(
    embeddings,
    dtype="float32"
)

# STEP 6: Create FAISS index

dimension = embedding_matrix.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embedding_matrix)

print("\nDocuments indexed successfully!")
print("Total vectors:", index.ntotal)

# STEP 7: Save FAISS index

faiss.write_index(index, "faiss_index.bin")

# STEP 8: Ask a question

question = input("\nAsk a question: ")

# STEP 9: Generate query embedding

query_response = client.embeddings.create(
    model="openai/text-embedding-3-small",
    input=question
)

query_embedding = query_response.data[0].embedding

query_vector = np.array(
    [query_embedding],
    dtype="float32"
)

# STEP 10: Search using FAISS

k = min(2, len(chunks))

distances, indices = index.search(
    query_vector,
    k
)

# STEP 11: Retrieve relevant chunks

context = "\n".join(
    chunks[i]
    for i in indices[0]
    if i != -1
)

print("\nRetrieved Context:")
print(context)

# STEP 12: Create prompt

prompt = f"""
Answer the question using only the given context.

Context:
{context}

Question:
{question}

If the answer is not available in the context,
say "Information not found in the document."
"""

# STEP 13: Generate answer using Ollama

response = ollama.chat(
    model="llama3.2:latest",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

# STEP 14: Display answer

print("\nAnswer:")
print(response["message"]["content"])

# import os
# import faiss
# import numpy as np
# from openai import OpenAI, AuthenticationError, APIError
# import ollama
# from langchain_text_splitters import RecursiveCharacterTextSplitter

# # STEP 1: Initialize OpenAI client
# if not os.getenv("OPENAI_API_KEY"):
#     raise ValueError("OpenAI API key not found!")

# client = OpenAI()

# # STEP 2: Read document
# with open("data.txt", "r", encoding="utf-8") as f:
#     text = f.read()

# if not text.strip():
#     raise ValueError("data.txt is empty!")

# # STEP 3: Split document into chunks
# splitter = RecursiveCharacterTextSplitter(
#     chunk_size=100,
#     chunk_overlap=20
# )

# chunks = splitter.split_text(text)

# print("Total chunks:", len(chunks))

# # STEP 4: Generate embeddings
# embeddings = []

# for i, chunk in enumerate(chunks):

#     response = client.embeddings.create(
#         model="text-embedding-3-small",
#         input=chunk
#     )

#     embedding = response.data[0].embedding
#     embeddings.append(embedding)

#     print(f"Embedded chunk {i + 1}/{len(chunks)}")

# # STEP 5: Convert embeddings to NumPy array
# embedding_matrix = np.array(
#     embeddings,
#     dtype="float32"
# )

# # STEP 6: Create FAISS index
# dimension = embedding_matrix.shape[1]

# index = faiss.IndexFlatL2(dimension)

# index.add(embedding_matrix)

# print("\nDocuments indexed successfully!")
# print("Total vectors:", index.ntotal)

# # STEP 7: Save FAISS index
# faiss.write_index(index, "faiss_index.bin")

# # STEP 8: Ask a question
# question = input("\nAsk a question: ")

# # STEP 9: Generate query embedding
# query_response = client.embeddings.create(
#     model="text-embedding-3-small",
#     input=question
# )

# query_embedding = query_response.data[0].embedding

# query_vector = np.array(
#     [query_embedding],
#     dtype="float32"
# )

# # STEP 10: Search using FAISS
# k = min(2, len(chunks))

# distances, indices = index.search(
#     query_vector,
#     k
# )

# # STEP 11: Retrieve relevant chunks
# context = "\n".join(
#     chunks[i]
#     for i in indices[0]
#     if i != -1
# )

# print("\nRetrieved Context:")
# print(context)

# # STEP 12: Create prompt
# prompt = f"""
# Answer the question using only the given context.

# Context:
# {context}

# Question:
# {question}

# If the answer is not available in the context,
# say "Information not found in the document."
# """

# # STEP 13: Generate answer using Ollama
# response = ollama.chat(
#     model="llama3.2:latest",
#     messages=[
#         {
#             "role": "user",
#             "content": prompt
#         }
#     ]
# )
# # STEP 14: Display answer
# print("\nAnswer:")
# print(response["message"]["content"])
