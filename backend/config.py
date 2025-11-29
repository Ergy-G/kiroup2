"""
Configuration settings for KidPot backend
"""
import os

# LLM Configuration
# Options: "phi3:latest", "llama3", "tinyllama", "gemma:2b"
# Use "phi3:latest" for a good balance of speed and quality (small model)
# Use "llama3" for higher quality but slower speed
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "phi3:latest")

# Ollama API URL
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")

# RAG Configuration
RAG_TOP_K = 3
RAG_TEMPERATURE = 0.3

# Vector Store Configuration
VECTOR_STORE_PATH = os.path.join(os.getcwd(), "chroma_db")
