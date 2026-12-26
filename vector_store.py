from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Step 1: Load PDF
reader = PdfReader("data/sample.pdf")

documents = []

for i, page in enumerate(reader.pages):
    text = page.extract_text() or ""
    documents.append(
        Document(
            page_content=text,
            metadata={"page": i + 1}
        )
    )

# Step 2: Split text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Total chunks:", len(chunks))

# Step 3: Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 4: Create FAISS vector store
vector_store = FAISS.from_documents(
    documents=chunks,
    embedding=embedding_model
)

# Step 5: Save vector store
vector_store.save_local("faiss_index")

print("FAISS vector store created successfully!")
