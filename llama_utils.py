from llama_index.core import VectorStoreIndex, StorageContext, Document
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.core.settings import Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import chromadb
import os

PERSIST_DIR = "./chroma_index"

# Setup Chroma + Embedding model
def build_llama_index_from_chunks(doc_id, chunks):
    # Setup Chroma client
    chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)
    chroma_store = ChromaVectorStore(chroma_collection=chroma_client.get_or_create_collection(doc_id))

    # Convert chunks to Document objects
    documents = [Document(text=chunk) for chunk in chunks]
    
    # Parse documents into nodes
    node_parser = SimpleNodeParser()
    nodes = node_parser.get_nodes_from_documents(documents)

    # Setup embedding model
    embedding_model_path = "./../all-MiniLM-L6-v2"
    embed_model = HuggingFaceEmbedding(model_name=embedding_model_path)
    
    # Configure global settings (replaces ServiceContext)
    Settings.embed_model = embed_model
    
    # Setup storage context
    storage_context = StorageContext.from_defaults(vector_store=chroma_store)

    # Create index
    index = VectorStoreIndex(nodes, storage_context=storage_context)
    return index
