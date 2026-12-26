import streamlit as st

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

from config import GOOGLE_API_KEY


# 1. Page configuration
st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📄",
    layout="centered"
)

st.title("📄 AI PDF Chatbot")
st.write("Upload a PDF and ask questions about its content.")


# 2. Load AI models
@st.cache_resource
def load_models():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GOOGLE_API_KEY
    )

    return embedding_model, llm


embedding_model, llm = load_models()


# 3. Upload PDF
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


if uploaded_file:

    # 4. Read PDF
    reader = PdfReader(uploaded_file)

    documents = []

    for i, page in enumerate(reader.pages):

        text = page.extract_text() or ""

        if text.strip():

            documents.append(
                Document(
                    page_content=text,
                    metadata={"page": i + 1}
                )
            )

    if not documents:
        st.error("No readable text found in this PDF.")

    else:

        # 5. Split text into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        chunks = splitter.split_documents(documents)

        # 6. Create FAISS vector database
        with st.spinner("Processing your PDF..."):

            vector_store = FAISS.from_documents(
                chunks,
                embedding_model
            )

        st.success("PDF processed successfully!")

        st.write(f"Total pages: {len(documents)}")
        st.write(f"Total chunks: {len(chunks)}")

        st.divider()

        # 7. Ask question
        question = st.text_input(
            "Ask a question about your PDF:"
        )

        if question:

            # 8. Retrieve relevant chunks
            retriever = vector_store.as_retriever(
                search_kwargs={"k": 3}
            )

            results = retriever.invoke(question)

            context = "\n\n".join(
                doc.page_content for doc in results
            )

            # 9. Create prompt
            prompt = f"""
            You are a helpful PDF assistant.

            Answer the question using only the provided context.
            If the answer is unavailable, say that the PDF
            does not contain the information.

            Context:
            {context}

            Question:
            {question}

            Answer:
            """

            # 10. Generate answer using Gemini
            with st.spinner("Generating answer..."):

                response = llm.invoke(prompt)

            # 11. Extract only text from Gemini response
            answer = response.content

            if isinstance(answer, list):

                answer = "".join(
                    item["text"]
                    for item in answer
                    if isinstance(item, dict)
                    and item.get("type") == "text"
                )

            # 12. Display answer
            st.subheader("Answer")
            st.write(answer)
