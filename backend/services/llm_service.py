import requests
import json
import re
import random

from config import LLM_MODEL_NAME, OLLAMA_URL

MODEL_NAME = LLM_MODEL_NAME

def fallback_processor(text: str, mode: str):
    """Fallback logic if LLM fails."""
    if mode == "summary":
        return text[:200] + "..."
    elif mode == "explain":
        return "شرح: " + text[:150]
    elif mode == "simplify":
        return text
    elif mode == "quiz":
        return [
            {"question": "فهمت إيه؟", "options": ["شوية", "كتير", "مفيش"], "answer": "كتير"},
            {"question": "النص حلو؟", "options": ["آه", "لأ", "مش عارف"], "answer": "آه"}
        ]
    return text

def process_with_ollama(text: str, mode: str, **kwargs) -> str | list | dict:
    """
    Process text using Ollama for summary, explanation, simplification, or quiz.
    Accepts optional arguments (temperature, num_predict, etc.) via kwargs.
    """
    # Strict instruction format for detailed persona
    base_instruction = """Instruct: You are an Egyptian explainer assistant. 
Your job is to explain any text in a friendly, simple, warm Egyptian Arabic tone (عامية مصرية). 

Your explanation must:
- be clear and easy to understand  
- cover ALL ideas and key points in the text (without skipping anything)
- avoid formal or classical Arabic completely
- sound like you're talking directly to a friend
- use simple examples from daily life
- break difficult concepts into small, easy pieces
- keep the tone warm, positive, and encouraging
- write full paragraphs, not short fragments
- explain the idea smoothly and naturally as if you are chatting

Always respond in pure Egyptian Arabic (عامية مصرية) only.
"""
    
    prompts = {
        "summary": f"{base_instruction}\nTask: Summarize the following text for me in Egyptian Arabic:\n{text}\nOutput:",
        "explain": f"{base_instruction}\nTask: Explain the following text to me fully and simply in Egyptian Arabic:\n{text}\nOutput:",
        "simplify": f"{base_instruction}\nTask: Rewrite the following text for me using very simple words in Egyptian Arabic:\n{text}\nOutput:",
        "quiz": f"{base_instruction}\nTask: Create simple questions (JSON format) based on this text:\n{text}\nOutput:",
    }

    prompt = prompts.get(mode, text)

    # Default options
    options = {
        "temperature": 0.3,
        "num_predict": 800,
        "seed": random.randint(1, 1000000),
    }
    
    # Override with any provided kwargs
    options.update(kwargs)

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": options,
    }
    
    try:
        print(f"[DEBUG] Sending request to Ollama with model: {MODEL_NAME}")
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        print(f"[DEBUG] Response status code: {response.status_code}")
        
        if response.status_code == 200:
            res_text = response.json().get("response", "")
            print(f"[DEBUG] Response length: {len(res_text)} characters")
            
            if mode == "quiz":
                return _parse_quiz_response(res_text, text, mode)
                
            return res_text
        else:
            print(f"[ERROR] LLM returned status {response.status_code}")
            print(f"[ERROR] Response content: {response.text}")
            return f"آسف! 😔 (LLM Error: {response.status_code})"
    except Exception as e:
        print(f"[ERROR] LLM Error: {e}")
        import traceback
        traceback.print_exc()
        return "في مشكلة! 🔌"

def _parse_quiz_response(res_text: str, original_text: str, mode: str):
    """Helper to parse JSON quiz response."""
    try:
        if "```json" in res_text:
            res_text = res_text.split("```json")[1].split("```")[0].strip()
        elif "```" in res_text:
            res_text = res_text.split("```")[1].split("```")[0].strip()
        
        json_match = re.search(r'\[.*\]', res_text, re.DOTALL)
        if json_match:
            res_text = json_match.group(0)
        
        quiz_data = json.loads(res_text)
        if isinstance(quiz_data, list) and len(quiz_data) > 0:
            return quiz_data
        return fallback_processor(original_text, mode)
    except Exception:
        return fallback_processor(original_text, mode)

def chat_with_ollama(history: list, question: str, name: str = "صديقي") -> str:
    """
    Chat with the LLM maintaining some context (history not fully used in simple prompt yet, 
    but structure allows for it).
    """
    # Construct prompt with history if needed, for now keeping it simple as per previous logic
    # but we can improve to include previous turns if history is passed correctly.
    
    prompt = f"""Instruct: You are a friendly Egyptian assistant named KidPot. 
Chat with a child named {name} in Egyptian Arabic (عامية مصرية).
Be kind, funny, and encouraging. Keep answers short and simple.

User: {question}
Output:"""
    
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.7,
            "num_predict": 200,
        },
    }
    
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        if response.status_code == 200:
            return response.json().get("response", "")
        return "آسف! 😔"
    except Exception as e:
        print(f"[ERROR] Chat Error: {e}")
        return "في مشكلة! 🔌"
