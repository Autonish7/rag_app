from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import torch
from pdf_utils import save_embedding_to_disk, load_all_embeddings
from collections import defaultdict
import openai
import os, json, logging, warnings
from os import environ as env
from dotenv import load_dotenv
from datetime import datetime
from chroma_utils import query_chroma
from smart_chunker import smart_chunk_text


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '.env'))


answer_schema = {
    "name": "answer_question",
    "description": "Answer questions based on context",
    "parameters": {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "The answer to the question"
            },
            "keywords": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Relevant keywords from the context and question"
            },
            "sources": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Source references or citations used in the answer"
            }
        },
        "required": ["answer", "keywords", "sources"]
    }
}

search_chunks_schema = {
    "name": "search_chunks",
    "description": "Search the document database for relevant chunks.",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "doc_id": {"type": "string"}
        },
        "required": ["question", "doc_id"]
    }
}

summarize_context_schema = {
    "name": "summarize_context",
    "description": "Summarize a block of text.",
    "parameters": {
        "type": "object",
        "properties": {
            "context": {"type": "string"}
        },
        "required": ["context"]
    }
}

evaluate_answer_schema = {
    "name": "evaluate_answer",
    "description": "Grade an answer given the question and original context.",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "answer": {"type": "string"},
            "context": {"type": "string"}
        },
        "required": ["question", "answer", "context"]
    }
}

# New format (tools) - wrap in tools array
tools_schema = [
        { "type": "function", "function": answer_schema},
        {"type": "function", "function": search_chunks_schema},
        {"type": "function", "function": summarize_context_schema},
        {"type": "function", "function": evaluate_answer_schema}
    ]

if os.path.exists(env_path):
    load_dotenv(dotenv_path=env_path)
else:
    warnings.warn("⚠️ .env file not found at expected location.")

openai.api_key = env.get("OPENAI_API_KEY")

# Global memory (in-memory for now)
pdf_chunks_store = defaultdict(list)
pdf_embeddings_store = defaultdict(list)

def get_openai_answer(prompt):
    response = openai.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        top_p=0.9,
    )
    return response.choices[0].message.content

def init_model_and_embeddings():
    model_path = "./../distilgpt"
    embedding_model_path = "./../all-MiniLM-L6-v2"
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast = False)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    embed_model = SentenceTransformer(embedding_model_path)
    chunks, embeddings = load_all_embeddings()
    pdf_chunks_store.update(chunks)
    pdf_embeddings_store.update(embeddings)
    return tokenizer, model, embed_model, [], [], device


def get_rag_answer(question, chunks, chunk_embeddings, embed_model, model, tokenizer, device, k=3, chunk_doc_ids=None):
    # Retrieve relevant chunks
    q_emb = embed_model.encode([question])
    similarities = cosine_similarity(q_emb, chunk_embeddings)[0]
    top_indices = similarities.argsort()[-k:][::-1]
    top_chunks = [chunks[i] for i in top_indices]

    matched_doc_ids = [chunk_doc_ids[i] for i in top_indices] if chunk_doc_ids else ["unknown"] * k

    # Create prompt
    context = "\n\n".join(top_chunks)
    prompt = f"Use the context below to answer the question:\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer: When answering, include references to the most relevant context chunk (e.g., '[Source: doc_id_1]')."

    # Code for Openai model
    answer = get_openai_answer(prompt)
    answer_only = answer.split("Answer:")[-1].strip()

    return answer_only, matched_doc_ids


def embed_chunks_for_pdf(doc_id, chunks):
    embedding_model_path = "./../all-MiniLM-L6-v2"
    embed_model = SentenceTransformer(embedding_model_path)
    embeddings = embed_model.encode(chunks)
    pdf_chunks_store[doc_id] = chunks
    pdf_embeddings_store[doc_id] = embeddings

    save_embedding_to_disk(doc_id, chunks, embeddings)


def score_chunks_by_relevance(question, chunks):
    prompt = (
        "Given the question below, score each chunk from 0 (not useful) to 1 (very useful) for answering it.\n"
        "Respond as JSON in this format:\n\n"
        "{\n"
        '  "scores": [0.9, 0.3, 0.7]\n'
        "}\n\n"
        f"Question: {question}\n\n"
        "Chunks:\n"
    )

    for i, chunk in enumerate(chunks):
        prompt += f"Chunk {i+1}: {chunk[:300].strip()}...\n\n"

    result = get_openai_answer(prompt)
    try:
        import json
        parsed = json.loads(result)
        return parsed.get("scores", [])
    except Exception as e:
        print("Error Parsing JSON", e)
        return [1.0] * len(chunks)
    

def get_openai_answer_function_call(prompt):
    try:
        response = openai.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            tools=[{
                "type": "function",
                "function": answer_schema
            }],
            tool_choice={"type": "function", "function": {"name": "answer_question"}},
            temperature=0.7
        )

        usage = response.usage
        
        # Collect usage data to return
        usage_data = {
            "tokens_prompt": usage.prompt_tokens,
            "tokens_completion": usage.completion_tokens,
            "tokens_total": usage.total_tokens,
            "cost_usd": usage.total_tokens * 0.00003
        }
    
        # Check message content
        message = response.choices[0].message
        if message.tool_calls:
            tool_call = message.tool_calls[0]

            arguments = tool_call.function.arguments
            return arguments, usage_data
        else:
            return {"answer": response.choices[0].message.content}, usage_data

    except Exception as e:
        return {"answer": f"Error: {str(e)}"}



def evaluate_rag_output(question, answer, context):
    prompt = f"""
        You are an expert evaluator of AI-generated answers.

        Please assess the following RAG (retrieval-augmented generation) result.

        Give your response in valid JSON with the following structure:
        {{
        "score": 1-5,
        "hallucination": true/false,
        "feedback": "... reasoning ..."
        }}

        Question: {question}

        Context:
        {context}

        Answer:
        {answer}
    """
    response = openai.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    try:
        return json.loads(response.choices[0].message.content)
    except:
        return {"score": 1, "hallucination": True, "feedback": "Failed to parse evaluation."}



def setup_evaluation_logger():
    """Setup dedicated logger for RAG evaluations"""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    eval_logger = logging.getLogger('rag_evaluation')
    eval_logger.setLevel(logging.INFO)
    
    # Create file handler with timestamp in filename
    log_filename = f"{log_dir}/rag_evaluations_{datetime.now().strftime('%Y%m%d')}.log"
    file_handler = logging.FileHandler(log_filename, encoding='utf-8')
    
    # Create formatter for structured logging
    formatter = logging.Formatter('%(asctime)s | %(message)s')
    file_handler.setFormatter(formatter)
    
    # Avoid duplicate handlers
    if not eval_logger.handlers:
        eval_logger.addHandler(file_handler)
    
    return eval_logger


def append_jsonl(file_path, data):
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def route_gpt_tool_call(user_input):
    response = openai.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": user_input}],
        tools=tools_schema,
        tool_choice="auto"   #tool_choice={"type": "function", "function": {"name": "answer_question"}},
    )

    call = response.choices[0].message.tool_calls[0].function if response.choices[0].message.tool_calls else None

    if not call:
        return {"response": response.choices[0].message.content}

    func_name = call.name
    args = json.loads(call.arguments)

    tool_fn = tool_lookup.get(func_name)
    if not tool_fn:
        return {"error": f"Tool '{func_name}' not implemented"}

    tool_result = tool_fn(**args)
    return {"tool_used": func_name, "tool_args": args, "tool_result": tool_result}

def search_chunks(question, doc_id):
    results = query_chroma(question, doc_id=doc_id)
    return {
        "chunks": results["documents"][0],
        "sources": [m["doc_id"] for m in results["metadatas"][0]]
    }


def summarize_context(context):
    return {
        "summary": f"Summary: {context[:200]}..."  # placeholder — could use GPT here too
    }


def evaluate_answer(question, answer, context):
    return evaluate_rag_output(question, answer, context)

tool_lookup = {
    "search_chunks": search_chunks,
    "summarize_context": summarize_context,
    "evaluate_answer": evaluate_answer
}