import os
import json

SESSIONS_DIR = "./sessions/"
os.makedirs(SESSIONS_DIR, exist_ok=True)

def save_chat_turn(session_id, user_message, model_response):
    file_path = os.path.join(SESSIONS_DIR, f"{session_id}.json")

    chat = []
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            chat = json.load(f)

    chat.append({"user": user_message, "bot": model_response})

    with open(file_path, "w") as f:
        json.dump(chat, f, indent=2)

def load_chat_history(session_id):
    file_path = os.path.join(SESSIONS_DIR, f"{session_id}.json")
    if not os.path.exists(file_path):
        return []
    with open(file_path, "r") as f:
        return json.load(f)