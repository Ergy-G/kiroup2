"""
Utility functions for KidPot backend
"""
import re
import os
import uuid
from typing import Optional


def clean_text(text: str) -> str:
    """
    Clean and normalize text by removing extra whitespace and special characters.
    
    Args:
        text: Input text to clean
        
    Returns:
        Cleaned text with normalized whitespace
    """
    if not text:
        return ""
    
    # Replace various whitespace characters with single space
    cleaned = text.replace('\r', ' ').replace('\n', ' ').replace('\t', ' ')
    
    # Remove multiple spaces
    cleaned = ' '.join(cleaned.split())
    
    return cleaned.strip()


def truncate_text(text: str, max_length: int = 1000, suffix: str = "...") -> str:
    """
    Truncate text to a maximum length while preserving word boundaries.
    
    Args:
        text: Text to truncate
        max_length: Maximum length of the output
        suffix: Suffix to add when text is truncated
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    
    # Find the last space before max_length
    truncated = text[:max_length - len(suffix)]
    last_space = truncated.rfind(' ')
    
    if last_space > 0:
        truncated = truncated[:last_space]
    
    return truncated + suffix


def generate_unique_filename(prefix: str = "file", extension: str = "tmp") -> str:
    """
    Generate a unique filename using UUID.
    
    Args:
        prefix: Prefix for the filename
        extension: File extension (without dot)
        
    Returns:
        Unique filename string
    """
    unique_id = uuid.uuid4().hex
    return f"{prefix}_{unique_id}.{extension}"


def safe_delete_file(filepath: str) -> bool:
    """
    Safely delete a file if it exists.
    
    Args:
        filepath: Path to the file to delete
        
    Returns:
        True if file was deleted, False otherwise
    """
    try:
        if os.path.exists(filepath):
            os.remove(filepath)
            return True
        return False
    except Exception as e:
        print(f"[WARNING] Failed to delete file {filepath}: {str(e)}")
        return False


def validate_text_length(text: str, min_length: int = 1, max_length: int = 50000) -> tuple[bool, Optional[str]]:
    """
    Validate that text is within acceptable length bounds.
    
    Args:
        text: Text to validate
        min_length: Minimum acceptable length
        max_length: Maximum acceptable length
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not text or len(text.strip()) < min_length:
        return False, f"النص قصير جداً. الحد الأدنى {min_length} حرف"
    
    if len(text) > max_length:
        return False, f"النص طويل جداً. الحد الأقصى {max_length} حرف"
    
    return True, None


def format_chat_history(history: list, max_messages: int = 10) -> list:
    """
    Format and limit chat history to prevent context overflow.
    
    Args:
        history: List of chat messages
        max_messages: Maximum number of messages to keep
        
    Returns:
        Formatted history list
    """
    if not history:
        return []
    
    # Keep only the most recent messages
    return history[-max_messages:] if len(history) > max_messages else history


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename by removing or replacing invalid characters.
    
    Args:
        filename: Original filename
        
    Returns:
        Sanitized filename safe for filesystem
    """
    # Remove or replace invalid characters
    sanitized = re.sub(r'[<>:"/\\|?*]', '_', filename)
    
    # Remove leading/trailing spaces and dots
    sanitized = sanitized.strip('. ')
    
    # Limit length
    max_length = 255
    if len(sanitized) > max_length:
        name, ext = os.path.splitext(sanitized)
        sanitized = name[:max_length - len(ext)] + ext
    
    return sanitized or "unnamed_file"


def extract_file_extension(filename: str) -> str:
    """
    Extract file extension from filename.
    
    Args:
        filename: Name of the file
        
    Returns:
        File extension (lowercase, without dot)
    """
    _, ext = os.path.splitext(filename)
    return ext.lstrip('.').lower()


def is_valid_pdf(filename: str) -> bool:
    """
    Check if a file is a PDF based on extension.
    
    Args:
        filename: Name of the file
        
    Returns:
        True if file is a PDF, False otherwise
    """
    return extract_file_extension(filename) == 'pdf'


def is_valid_audio(filename: str) -> bool:
    """
    Check if a file is a valid audio file based on extension.
    
    Args:
        filename: Name of the file
        
    Returns:
        True if file is an audio file, False otherwise
    """
    valid_extensions = {'wav', 'mp3', 'ogg', 'flac', 'm4a', 'webm'}
    return extract_file_extension(filename) in valid_extensions
