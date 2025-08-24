import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="pdf_chunks")
embedding_model_path = "./../all-MiniLM-L6-v2"

embed_model = SentenceTransformer(embedding_model_path)

def add_pdf_chunks_to_chroma(doc_id, chunks):
    print(f"✅ ADDING TO CHROMA: {doc_id}, {len(chunks)} chunks")

    embeddings = embed_model.encode(chunks).tolist()
    ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"doc_id": doc_id, "chunk_index": i} for i in range(len(chunks))]

    collection.add(
        documents=chunks,
        metadatas=metadatas,
        ids=ids,
        embeddings=embeddings
    )


def query_chroma(question, k=3, doc_id=None):
    q_embedding = embed_model.encode([question]).tolist()
    filter_by = {"doc_id": doc_id} if doc_id else None

    results = collection.query(query_embeddings=q_embedding, n_results=k, where=filter_by)
    return results



def show_all_doc_ids():
    all = collection.get()
    return {
        "count": len(all['documents']),
        "example_doc": all["documents"][0] if all["documents"] else None,
        "metadatas": all["metadatas"][0] if all["metadatas"] else None
    }