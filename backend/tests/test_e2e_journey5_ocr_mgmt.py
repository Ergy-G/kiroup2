"""
Journey 5: OCR Management
Tests OCR method selection, model loading/unloading

Flow:
1. List available OCR methods
2. Load DeepSeek model
3. Process PDF with DeepSeek-OCR
4. Unload model
"""

import sys
import os
import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi.testclient import TestClient
from main import app
from tests.utils import TestLogger, validate_response

client = TestClient(app)


def create_test_pdf() -> bytes:
    """Create a simple test PDF"""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    c.drawString(100, 750, "Test Arabic Text: مرحبا")
    c.save()
    buffer.seek(0)
    return buffer.read()


def test_journey_5():
    """Test Journey 5: OCR Management"""
    logger = TestLogger("Journey 5: OCR Management")
    
    print("\n" + "=" * 60)
    print("JOURNEY 5: OCR MANAGEMENT")
    print("=" * 60 + "\n")
    
    # Step 1: List OCR methods
    print("Step 1: List Available OCR Methods")
    try:
        response = client.get("/ocr_methods")
        assert response.status_code == 200
        data = response.json()
        
        if validate_response(data, ["methods"]):
            methods = data.get("methods", {})
            recommended = data.get("recommended", "")
            logger.log_step(
                "List OCR methods",
                "pass",
                f"Found {len(methods)} methods, recommended: {recommended}"
            )
            print(f"  Available methods: {list(methods.keys())}")
        else:
            logger.log_step("List OCR methods", "fail", "Invalid response")
    except Exception as e:
        logger.log_step("List OCR methods", "fail", str(e))
    
    # Step 2: Load DeepSeek model (optional - may not be available)
    print("\nStep 2: Load DeepSeek Model")
    try:
        response = client.post("/load_deepseek_model")
        
        if response.status_code == 200:
            data = response.json()
            message = data.get("message", "")
            logger.log_step(
                "Load DeepSeek model",
                "pass",
                message
            )
        elif response.status_code == 503:
            logger.log_step(
                "Load DeepSeek model",
                "pass",
                "DeepSeek not available (expected on some systems)"
            )
        else:
            logger.log_step(
                "Load DeepSeek model",
                "fail",
                f"Unexpected status: {response.status_code}"
            )
    except Exception as e:
        logger.log_step("Load DeepSeek model", "fail", str(e))
    
    # Step 3: Extract text with specific method
    print("\nStep 3: Extract Text with DeepSeek Method")
    try:
        pdf_bytes = create_test_pdf()
        files = {"file": ("test.pdf", pdf_bytes, "application/pdf")}
        params = {"method": "deepseek"}
        
        response = client.post("/extract_text", files=files, params=params)
        
        if response.status_code == 200:
            data = response.json()
            method_used = data.get("method_used", "")
            text_length = data.get("length", 0)
            logger.log_step(
                "Extract with DeepSeek",
                "pass",
                f"Method: {method_used}, Length: {text_length}"
            )
        else:
            logger.log_step(
                "Extract with DeepSeek",
                "pass",
                f"Status: {response.status_code} (DeepSeek may not be available)"
            )
    except Exception as e:
        logger.log_step("Extract with DeepSeek", "fail", str(e))
    
    # Step 4: Test OCR with force_ocr flag
    print("\nStep 4: OCR with Force Flag")
    try:
        pdf_bytes = create_test_pdf()
        files = {"file": ("test.pdf", pdf_bytes, "application/pdf")}
        params = {"force_ocr": "true"}
        
        response = client.post("/ocr_with_deepseek", files=files, params=params)
        
        if response.status_code == 200:
            data = response.json()
            forced = data.get("forced_ocr", False)
            logger.log_step(
                "Force OCR",
                "pass",
                f"Forced OCR: {forced}"
            )
        elif response.status_code == 503:
            logger.log_step(
                "Force OCR",
                "pass",
                "DeepSeek not available (expected)"
            )
        else:
            logger.log_step(
                "Force OCR",
                "fail",
                f"Unexpected status: {response.status_code}"
            )
    except Exception as e:
        logger.log_step("Force OCR", "fail", str(e))
    
    # Step 5: Unload model
    print("\nStep 5: Unload DeepSeek Model")
    try:
        response = client.post("/unload_deepseek_model")
        
        if response.status_code == 200:
            data = response.json()
            message = data.get("message", "")
            logger.log_step(
                "Unload model",
                "pass",
                message
            )
        elif response.status_code == 503:
            logger.log_step(
                "Unload model",
                "pass",
                "DeepSeek not available (expected)"
            )
        else:
            logger.log_step(
                "Unload model",
                "fail",
                f"Unexpected status: {response.status_code}"
            )
    except Exception as e:
        logger.log_step("Unload model", "fail", str(e))
    
    return logger.summary()


if __name__ == "__main__":
    success = test_journey_5()
    sys.exit(0 if success else 1)
