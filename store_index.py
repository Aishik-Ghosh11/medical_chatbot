"""Build the FAISS vector store from the PDFs in data/."""
from langchain_community.vectorstores import FAISS

from src.helper import download_hugging_face_embeddings, load_pdf, text_split

DATA_PATH = "data"
VECTOR_STORE_PATH = "vectorstore/medical_faiss"


def main():
    documents = load_pdf(DATA_PATH)
    if not documents:
        raise SystemExit(f"No PDF documents found in {DATA_PATH}.")
    chunks = text_split(documents)
    vectorstore = FAISS.from_documents(chunks, download_hugging_face_embeddings())
    vectorstore.save_local(VECTOR_STORE_PATH)
    print(f"Vector store saved to {VECTOR_STORE_PATH} ({len(chunks)} chunks).")


if __name__ == "__main__":
    main()
