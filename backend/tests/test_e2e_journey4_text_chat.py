"""
Journey 4: Text Processing & Chat
Tests text extraction, LLM processing, and chat functionality

Flow:
1. Extract text from PDF
2. Process text with different modes (summary, explain, simplify)
3. Test chat with conversation history
"""

import sys
import os
import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi.testclient import TestClient
from main import app
from tests.utils import TestLogger, validate_response, create_test_pdf_content

client = TestClient(app)


def create_simple_pdf() -> bytes:
    """Create a simple PDF for text extraction"""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    
    text = "هذا نص تجريبي بسيط للاختبار. يحتوي على معلومات عن العلوم."
    c.drawString(100, 750, text)
    c.save()
    
    buffer.seek(0)
    return buffer.read()


def test_journey_4():
    """Test Journey 4: Text Processing & Chat"""
    logger = TestLogger("Journey 4: Text Processing & Chat")
    
    print("\n" + "=" * 60)
    print("JOURNEY 4: TEXT PROCESSING & CHAT")
    print("=" * 60 + "\n")
    
    # Step 1: Extract text from PDF
    print("Step 1: Extract Text from PDF")
    try:
        pdf_bytes = create_simple_pdf()
        files = {"file": ("test.pdf", pdf_bytes, "application/pdf")}
        response = client.post("/extract_text", files=files)
        
        assert response.status_code == 200
        data = response.json()
        
        if validate_response(data, ["text", "method_used"]):
            text = data.get("text", "")
            method = data.get("method_used", "")
            logger.log_step(
                "Text extraction",
                "pass",
                f"Method: {method}, Length: {len(text)} chars"
            )
            extracted_text = text
        else:
            logger.log_step("Text extraction", "fail", "Invalid response")
            return logger.summary()
    except Exception as e:
        logger.log_step("Text extraction", "fail", str(e))
        return logger.summary()
    
    # Step 2: Process text - Summary mode
    print("\nStep 2: Process Text (Summary Mode)")
    try:
        payload = {
            "text": create_test_pdf_content(),
            "mode": "summary"
        }
        response = client.post("/process_text", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        if "result" in data:
            result = data.get("result", "")
            logger.log_step(
                "Summary mode",
                "pass",
                f"Generated summary ({len(result)} chars)"
            )
        else:
            logger.log_step("Summary mode", "fail", "No result in response")
    except Exception as e:
        logger.log_step("Summary mode", "fail", str(e))
    
    # Step 3: Process text - Explain mode
    print("\nStep 3: Process Text (Explain Mode)")
    try:
        payload = {
            "text": "التمثيل الضوئي",
            "mode": "explain"
        }
        response = client.post("/process_text", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        if "result" in data:
            result = data.get("result", "")
            logger.log_step(
                "Explain mode",
                "pass",
                f"Generated explanation ({len(result)} chars)"
            )
        else:
            logger.log_step("Explain mode", "fail", "No result in response")
    except Exception as e:
        logger.log_step("Explain mode", "fail", str(e))
    
    # Step 4: Process text - Simplify mode
    print("\nStep 4: Process Text (Simplify Mode)")
    try:
        payload = {
            "text": "التمثيل الضوئي عملية معقدة",
            "mode": "simplify"
        }
        response = client.post("/process_text", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        if "result" in data:
            result = data.get("result", "")
            logger.log_step(
                "Simplify mode",
                "pass",
                f"Generated simplified text ({len(result)} chars)"
            )
        else:
            logger.log_step("Simplify mode", "fail", "No result in response")
    except Exception as e:
        logger.log_step("Simplify mode", "fail", str(e))
    
    # Step 5: Chat without history
    print("\nStep 5: Chat (No History)")
    try:
        payload = {
            "history": [],
            "question": "ما هو التمثيل الضوئي؟",
            "name": "أحمد"
        }
        response = client.post("/chat", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        if "response" in data:
            chat_response = data.get("response", "")
            logger.log_step(
                "Chat (no history)",
                "pass",
                f"Response length: {len(chat_response)} chars"
            )
            first_response = chat_response
        else:
            logger.log_step("Chat (no history)", "fail", "No response")
            first_response = ""
    except Exception as e:
        logger.log_step("Chat (no history)", "fail", str(e))
        first_response = ""
    
    # Step 6: Chat with history
    print("\nStep 6: Chat (With History)")
    try:
        payload = {
            "history": [
                {"role": "user", "content": "ما هو التمثيل الضوئي؟"},
                {"role": "assistant", "content": first_response[:100]}
            ],
            "question": "ما أهميته؟",
            "name": "أحمد"
        }
        response = client.post("/chat", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        if "response" in data:
            chat_response = data.get("response", "")
            logger.log_step(
                "Chat (with history)",
                "pass",
                f"Response length: {len(chat_response)} chars"
            )
        else:
            logger.log_step("Chat (with history)", "fail", "No response")
    except Exception as e:
        logger.log_step("Chat (with history)", "fail", str(e))
    
    return logger.summary()


if __name__ == "__main__":
    success = test_journey_4()
    sys.exit(0 if success else 1)
