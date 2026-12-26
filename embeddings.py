from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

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

# Step 2: Split text into chunks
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

# Step 4: Convert chunks into embeddings
texts = [chunk.page_content for chunk in chunks]

vectors = embedding_model.embed_documents(texts)

# Step 5: Display results
print("Total embeddings:", len(vectors))
print("Dimensions of first embedding:", len(vectors[0]))
print("First embedding:")
print(vectors[0])
