from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from config import GOOGLE_API_KEY

# Step 1: Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 2: Load FAISS database
vector_store = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

# Step 3: Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

# Step 4: Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=GOOGLE_API_KEY
)

# Step 5: Ask a question
question = "What programming languages do I know?"

# Step 6: Retrieve relevant documents
documents = retriever.invoke(question)

context = "\n\n".join(
    document.page_content for document in documents
)

# Step 7: Create prompt
prompt = f"""
You are a helpful PDF assistant.

Answer the question using only the provided context.
If the answer is not available in the context,
say that the PDF does not contain the information.

Context:
{context}

Question:
{question}

Answer:
"""

# Step 8: Generate answer
response = llm.invoke(prompt)

print("\nQuestion:", question)
print("\nAnswer:")
print(response.content[0]["text"])
