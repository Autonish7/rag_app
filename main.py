from fastapi import FastAPI, Request, UploadFile, File
import os, logging, json
from datetime import datetime
from pydantic import BaseModel
from model_utils import init_model_and_embeddings, get_rag_answer, embed_chunks_for_pdf, pdf_chunks_store
from model_utils import pdf_embeddings_store, get_openai_answer, score_chunks_by_relevance, get_openai_answer_function_call, route_gpt_tool_call
from model_utils import evaluate_rag_output, setup_evaluation_logger, append_jsonl
from pdf_utils import extract_text_from_pdf, chunk_text
from collections import defaultdict, deque
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi import Form
from session_utils import save_chat_turn, load_chat_history
from chroma_utils import add_pdf_chunks_to_chroma, query_chroma
from smart_chunker import smart_chunk_text
from agent_utils import get_agent
from llama_utils import build_llama_index_from_chunks


app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

UPLOAD_FOLDER = "./uploaded"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

tokenizer, model, embed_model, chunks, chunk_embeddings, device = init_model_and_embeddings()
chat_history = defaultdict(lambda: deque(maxlen=5))

# Initialize the logger
eval_logger = setup_evaluation_logger()

class Question(BaseModel):
    question:str
    doc_id: str


class GlobalQuestion(BaseModel):
    question: str


class ChatRequest(BaseModel):
    session_id: str
    message: str
    doc_id: str


class ChromaQuestion(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/ask")
async def ask_question(payload: Question):
    results = query_chroma(payload.question, doc_id=payload.doc_id)
    chunks = results["documents"][0]
    doc_ids = [m["doc_id"] for m in results["metadatas"][0]]

    context = "\n\n".join(chunks)
    prompt = f"Use the context below to answer the question:\n\nContext:\n{context}\n\nQuestion: {payload.question}\nAnswer:"

    answer = get_openai_answer(prompt)
    return {"answer": answer, "source_documents": list(set(doc_ids))}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if file.filename in pdf_embeddings_store:
        return {"message": f"{file.filename} already processed and loaded."}

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    print(f"Processing file: {file.filename}")
    print(f"File path: {file_path}")
    
    # Save file
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)
    
    # Check file size
    file_size = os.path.getsize(file_path)
    print(f"File size: {file_size} bytes")
    
    # Extract text with error handling
    try:
        text = extract_text_from_pdf(file_path)
        print(f"Extracted text length: {len(text)}")
        print(f"Text preview (first 200 chars): {text[:200]}")
        
        if not text or len(text.strip()) == 0:
            return {"error": f"No text could be extracted from {file.filename}. It might be an image-based PDF."}
        
    except Exception as e:
        print(f"Error extracting text: {e}")
        return {"error": f"Failed to extract text from {file.filename}: {str(e)}"}
    
    # Smart chunk with validation
    try:
        chunks = smart_chunk_text(text, max_tokens=300, model_name='gpt-4')
        print(f"Number of chunks created: {len(chunks)}")
        
        if not chunks or len(chunks) == 0:
            return {"error": f"No chunks created from {file.filename}. Text might be too short or invalid."}
        
        # Show first chunk preview
        if chunks:
            print(f"First chunk preview: {chunks[0][:100]}")
            
    except Exception as e:
        print(f"Error during chunking: {e}")
        return {"error": f"Failed to chunk text from {file.filename}: {str(e)}"}
    
    # Add to chroma with validation
    try:
        add_pdf_chunks_to_chroma(file.filename, chunks)
        embed_chunks_for_pdf(file.filename, chunks)
        build_llama_index_from_chunks(file.filename, chunks)
        
    except Exception as e:
        print(f"Error adding to chroma: {e}")
        return {"error": f"Failed to process chunks for {file.filename}: {str(e)}"}

    return {"message": f"{file.filename} uploaded and processed successfully."}

@app.post("/ask-any")
async def ask_any_question(payload: GlobalQuestion):
    all_chunks = []
    all_embeddings = []
    all_doc_ids = []

    for doc_id in pdf_chunks_store:
        all_chunks.extend(pdf_chunks_store[doc_id])
        all_embeddings.extend(pdf_embeddings_store[doc_id])
        all_doc_ids.extend([doc_id] * len(pdf_chunks_store[doc_id]))

    if not all_chunks:
        return {"error": "No document loaded"}

    answer, matched_docs = get_rag_answer(
            payload.question,
            all_chunks,
            all_embeddings,
            embed_model,
            model,
            tokenizer,
            device,
            k=3,
            chunk_doc_ids=all_doc_ids
        )

    return {"answer": answer, "matched_documents": list(set(matched_docs))}


@app.post("/chat")
async def chat(payload: ChatRequest):
    start_time = datetime.now()
    results = query_chroma(payload.message, doc_id=payload.doc_id)
    chunks = results["documents"][0]
    doc_ids = [m["doc_id"] for m in results["metadatas"][0]]

    #Score chunks
    scores = score_chunks_by_relevance(payload.message, chunks)
    scored = list(zip(chunks, scores))
    scored = sorted(scored, key=lambda x: x[1], reverse=True)
    top_chunks = [chunk for chunk, score in scored[:3] if score > 0.3]

    context = "\n\n".join(top_chunks)
    prompt = f"""
                You are a helpful assistant. Use the context below to answer the user's question.

                Respond in **valid JSON** format with this structure:
                {{
                "answer": "...",
                "keywords": ["..."],
                "sources": ["..."]
                }}

                Context:
                {context}

                Question: {payload.message}
            """

    answer_result = get_openai_answer_function_call(prompt)

    if isinstance(answer_result, tuple):
        answer, usage_data = answer_result
    else:
        answer = answer_result
        usage_data = {}

    # Parse the answer
    if isinstance(answer, str):
        try:
            parsed = json.loads(answer)
        except json.JSONDecodeError as e:
            parsed = {"answer": "Error parsing JSON response", "keywords": [], "sources": []}
    elif isinstance(answer, dict):
        parsed = answer
    else:
        parsed = {"answer": str(answer), "keywords": [], "sources": []}

    parsed.setdefault("answer", "No answer provided")
    parsed.setdefault("keywords", [])
    parsed.setdefault("sources", [])

    save_chat_turn(payload.session_id, payload.message, parsed)

    evaluation = evaluate_rag_output(
        payload.message,
        parsed["answer"],
        context  # the chunk context used
    )

    processing_time = (datetime.now() - start_time).total_seconds()

    log_data = {
        "timestamp": start_time.isoformat(),
        "session_id": payload.session_id,
        "doc_id": payload.doc_id,
        "user_question": payload.message,
        "answer": parsed["answer"],
        "keywords": parsed["keywords"],
        "sources": parsed["sources"],
        "context_chunks_count": len(top_chunks),
        "context_length": len(context),
        "chunk_scores": scores[:3],  # Top 3 scores
        "evaluation": evaluation,
        "processing_time_seconds": processing_time,
        "status": "success",
        **usage_data
    }

    log_data["is_bad_response"] = (evaluation["score"] <= 3 or evaluation["hallucination"] is True)

    eval_logger.info(json.dumps(log_data, ensure_ascii=False))
    append_jsonl("logs/rag_log.jsonl", log_data)

    return {
        "answer": parsed["answer"],
        "keywords": parsed["keywords"],
        "sources": parsed["sources"],
        "evaluation": f"Score: {evaluation['score']} - Hallucination: {evaluation['hallucination']}",
        "chat_history": load_chat_history(payload.session_id)
    }


@app.get("/documents")
async def get_documents():
    return list(pdf_chunks_store.keys())


@app.get("/history/{session_id}")
async def get_history(session_id: str):
    return load_chat_history(session_id)


@app.post("/ask-chroma")
async def ask_using_chroma(payload: ChromaQuestion):
    results = query_chroma(payload.question)
    chunks = results["documents"][0]
    doc_ids = [m["doc_id"] for m in results["metadatas"][0]]

    # Prompt LLM (GPT-4) using these chunks
    context = "\n\n".join(chunks)
    prompt = f"Use the context below to answer the question:\n\nContext:\n{context}\n\nQuestion: {payload.question}\nAnswer:"

    answer = get_openai_answer(prompt)
    return {"answer": answer, "source_documents": list(set(doc_ids))}



@app.get("/chroma/docs")
async def list_chroma_docs():
    from chroma_utils import show_all_doc_ids
    return show_all_doc_ids()



@app.get("/metrics", response_class=JSONResponse)
async def get_metrics():
    with open("logs/rag_log.jsonl", "r", encoding="utf-8") as f:
        logs = [json.loads(line) for line in f.readlines()]
    return logs


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse("metrics.html", {"request": request})



@app.post("/tool-agent")
async def tool_agent_route(payload: GlobalQuestion):
    from model_utils import route_gpt_tool_call
    result = route_gpt_tool_call(payload.question)
    return result


@app.post("/agent-chat")
async def agent_chat(payload: ChatRequest):
    agent = get_agent()
    response = agent.run(f"{payload.message}. Use doc_id={payload.doc_id}")
    return {"agent_response": response}