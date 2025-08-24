import nltk
import tiktoken

def get_token_count(text, model_name = 'gpt-4'):
    enc = tiktoken.encoding_for_model(model_name)
    return len(enc.encode(text))


def smart_chunk_text(text, max_tokens=300, model_name = 'gpt-4'):
    sentences = nltk.sent_tokenize(text)
    chunks = []
    current_chunk = ''

    for sentence in sentences:
        current_chunk += " " + sentence if current_chunk else sentence
        token_count = get_token_count(current_chunk, model_name)

        if token_count >= max_tokens:
            chunks.append(current_chunk.strip())
            current_chunk = ''

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks