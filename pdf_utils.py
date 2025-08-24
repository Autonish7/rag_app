import fitz  # PyMuPDF
import os, pickle

DATA_DIR = "./data/"
os.makedirs(DATA_DIR, exist_ok=True)


def extract_text_from_pdf(pdf_path):
    print(f"Opening PDF: {pdf_path}")
    
    try:
        doc = fitz.open(pdf_path)
        print(f"PDF opened. Pages: {len(doc)}")
        
        if len(doc) == 0:
            print("PDF has no pages")
            return ""
        
        text = ""
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_text = page.get_text()
            print(f"Page {page_num + 1}: {len(page_text)} characters")
            
            # Check if page has images (might be scanned)
            image_list = page.get_images()
            print(f"Page {page_num + 1}: {len(image_list)} images")
            
            text += page_text
        
        doc.close()
        
        # Clean up text
        text = text.strip()
        print(f"Total extracted text: {len(text)} characters")
        
        return text
        
    except Exception as e:
        print(f"Error in extract_text_from_pdf: {e}")
        return ""


def chunk_text(text, chunk_size=200):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]


def save_embedding_to_disk(doc_id, chunks, embeddings):
    file_path = os.path.join(DATA_DIR, f"{doc_id}.pkl")
    with open(file_path, "wb") as f:
        pickle.dump({"chunks": chunks, "embeddings": embeddings}, f)


def load_all_embeddings():
    chunk_store = {}
    embedding_store = {}

    for file in os.listdir(DATA_DIR):
        if file.endswith(".pkl"):
            doc_id = file.replace(".pkl", "")
            with open(os.path.join(DATA_DIR, file), "rb") as f:
                data = pickle.load(f)
                chunk_store[doc_id] = data["chunks"]
                embedding_store[doc_id] = data["embeddings"]

    return chunk_store, embedding_store