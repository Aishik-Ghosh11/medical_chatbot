"""Document loading, chunking and embeddings for the medical RAG app."""
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf(data_path):
    """Load every *.pdf file in `data_path` (non-recursive)."""
    loader = DirectoryLoader(data_path, glob="*.pdf", loader_cls=PyPDFLoader, show_progress=True)
    documents = loader.load()
    print(f"Loaded {len(documents)} page(s) from {data_path}.")
    return documents


def text_split(extracted_data):
    """Split documents into overlapping chunks of about 500 characters."""
    if not extracted_data:
        print("No documents provided for splitting.")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = splitter.split_documents(extracted_data)
    print(f"Split {len(extracted_data)} document(s) into {len(chunks)} chunk(s).")
    return chunks


def download_hugging_face_embeddings():
    """Return the sentence-transformers embedding model (CPU)."""
    print("Loading embedding model: sentence-transformers/all-MiniLM-L6-v2 ...")
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )
