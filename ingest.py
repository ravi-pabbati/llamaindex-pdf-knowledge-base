import chromadb
from pathlib import Path
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.readers.file import PyMuPDFReader

from config import (
    DOCS_DIR, CHROMA_DIR, COLLECTION_NAME,
    CHUNK_SIZE, CHUNK_OVERLAP, EMBED_MODEL, LLM_MODEL,
)


def configure_settings():
    Settings.llm = OpenAI(model=LLM_MODEL, temperature=0.2)
    Settings.embed_model = OpenAIEmbedding(model=EMBED_MODEL)
    Settings.node_parser = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


def _load_pdfs() -> list:
    reader = PyMuPDFReader()
    documents = []
    for pdf_path in Path(DOCS_DIR).glob("*.pdf"):
        docs = reader.load(file_path=pdf_path)
        for doc in docs:
            doc.metadata["file_name"] = pdf_path.name
        documents.extend(docs)
    return documents


def build_index() -> VectorStoreIndex:
    configure_settings()

    documents = _load_pdfs()

    db = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        db.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = db.create_collection(COLLECTION_NAME)

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context, show_progress=True
    )
    return index


def load_existing_index() -> VectorStoreIndex:
    configure_settings()

    db = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = db.get_collection(COLLECTION_NAME)  # raises if not found

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)
