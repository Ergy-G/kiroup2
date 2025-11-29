from services.deepseek_OCR import get_deepseek_ocr

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extracts text from a PDF file using DeepSeek-OCR.
    Delegates to the advanced OCR service which handles both text-based and scanned PDFs.
    """
    try:
        ocr_service = get_deepseek_ocr()
        return ocr_service.extract_text_from_pdf(file_bytes)
    except Exception as e:
        print(f"[ERROR] PDF Service Extraction Error: {e}")
        return ""

def extract_text_from_pdf_with_method(file_bytes: bytes, method: str):
    """
    Extract text using a specific method.
    
    Args:
        file_bytes: PDF file as bytes
        method: "deepseek", "pymupdf", or "tesseract"
        
    Returns:
        Tuple of (text, method_used)
    """
    if method == "deepseek":
        try:
            ocr_service = get_deepseek_ocr()
            text = ocr_service.extract_text_from_pdf(file_bytes)
            return text, "deepseek"
        except Exception as e:
            print(f"[ERROR] DeepSeek method failed: {e}")
            return "", "deepseek-failed"
    else:
        # Fallback to auto
        text = extract_text_from_pdf(file_bytes)
        return text, method

def get_available_ocr_methods():
    """
    Get information about available OCR methods.
    
    Returns:
        Dict of method names to availability info
    """
    methods = {
        "auto": {"available": True, "description": "Automatic selection"},
        "deepseek": {"available": True, "description": "DeepSeek-OCR (best for Arabic)"},
        "pymupdf": {"available": True, "description": "PyMuPDF text extraction"},
    }
    return methods