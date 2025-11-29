"""
DeepSeek-OCR Service for KidPot
Advanced OCR with superior Arabic text recognition
"""

import os
import io
from typing import Union, List, Dict, Optional, Tuple
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer
import fitz  # PyMuPDF
from pdf2image import convert_from_bytes

class DeepSeekOCRService:
    """
    Advanced OCR service using DeepSeek-OCR model
    Replaces Tesseract with better Arabic support and document understanding
    """
    
    def __init__(self, model_name: str = "deepseek-ai/DeepSeek-OCR", device: str = "auto"):
        """
        Initialize DeepSeek-OCR service
        
        Args:
            model_name: HuggingFace model identifier
            device: "auto", "cuda", "cpu", or specific device
        """
        self.model_name = model_name
        self.device = self._determine_device(device)
        self.model = None
        self.tokenizer = None
        self.is_loaded = False
        
        # Configuration
        self.config = {
            "base_size": 1024,
            "max_new_tokens": 4096,
            "temperature": 0.1,
            "top_p": 0.95,
            "do_sample": False,
        }
        
        # Prompts
        self.prompts = {
            "markdown": "<image>\n<|grounding|>Convert the document to markdown.",
            "free_ocr": "<image>\nFree OCR.",
            "arabic_optimized": "<image>\n<|grounding|>Convert this document to markdown. Preserve all Arabic text exactly as shown with proper diacritics and formatting.",
        }
        
        print(f"[DeepSeek-OCR] Initialized (device: {self.device})")
    
    def _determine_device(self, device: str) -> str:
        """Determine which device to use"""
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device
    
    def load_model(self) -> bool:
        """
        Load DeepSeek-OCR model and tokenizer
        
        Returns:
            True if successful, False otherwise
        """
        if self.is_loaded:
            print("[DeepSeek-OCR] Model already loaded")
            return True
        
        try:
            print(f"[DeepSeek-OCR] Loading model: {self.model_name}")
            print("[DeepSeek-OCR] This may take several minutes on first run...")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map=self.device,
            )
            
            self.model.eval()
            self.is_loaded = True
            
            print(f"[DeepSeek-OCR] [OK] Model loaded successfully on {self.device}")
            return True
            
        except Exception as e:
            print(f"[DeepSeek-OCR] [FAIL] Failed to load model: {e}")
            self.is_loaded = False
            return False
    
    def _check_model_loaded(self):
        """Ensure model is loaded, load if necessary"""
        if not self.is_loaded:
            if not self.load_model():
                raise RuntimeError("Failed to load DeepSeek-OCR model")
    
    def _is_text_based_pdf(self, pdf_bytes: bytes) -> bool:
        """
        Check if PDF contains extractable text
        
        Args:
            pdf_bytes: PDF file as bytes
            
        Returns:
            True if text-based, False if scanned/image-based
        """
        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            
            # Check first 3 pages or all pages if fewer
            pages_to_check = min(3, len(doc))
            
            for i in range(pages_to_check):
                text = doc[i].get_text().strip()
                # If we find substantial text, it's text-based
                if len(text) > 100:
                    doc.close()
                    return True
            
            doc.close()
            return False
            
        except Exception as e:
            print(f"[DeepSeek-OCR] Error checking PDF type: {e}")
            return False
    
    def _extract_text_from_text_pdf(self, pdf_bytes: bytes) -> str:
        """
        Extract text directly from text-based PDF
        
        Args:
            pdf_bytes: PDF file as bytes
            
        Returns:
            Extracted text
        """
        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            text_parts = []
            
            for page_num in range(len(doc)):
                text = doc[page_num].get_text()
                if text.strip():
                    text_parts.append(f"--- Page {page_num + 1} ---\n{text}")
            
            doc.close()
            return "\n\n".join(text_parts)
            
        except Exception as e:
            print(f"[DeepSeek-OCR] Error extracting PDF text: {e}")
            return ""
    
    def _pdf_to_images(self, pdf_bytes: bytes, dpi: int = 300) -> List[Image.Image]:
        """
        Convert PDF pages to images for OCR
        
        Args:
            pdf_bytes: PDF file as bytes
            dpi: Resolution for conversion
            
        Returns:
            List of PIL Images
        """
        try:
            images = convert_from_bytes(pdf_bytes, dpi=dpi)
            print(f"[DeepSeek-OCR] Converted PDF to {len(images)} images")
            return images
            
        except Exception as e:
            print(f"[DeepSeek-OCR] Error converting PDF to images: {e}")
            return []
    
    def _run_ocr_on_image(
        self, 
        image: Union[Image.Image, bytes],
        prompt: str = None,
        **kwargs
    ) -> str:
        """
        Run OCR on a single image
        
        Args:
            image: PIL Image or image bytes
            prompt: Custom prompt (defaults to Arabic-optimized)
            **kwargs: Additional inference parameters
            
        Returns:
            OCR result as string
        """
        self._check_model_loaded()
        
        # Convert bytes to PIL Image if needed
        if isinstance(image, bytes):
            image = Image.open(io.BytesIO(image)).convert("RGB")
        
        # Use Arabic-optimized prompt by default
        if prompt is None:
            prompt = self.prompts["arabic_optimized"]
        
        # Merge config with custom parameters
        params = {**self.config, **kwargs}
        
        try:
            with torch.no_grad():
                # Run inference using DeepSeek's infer method
                result = self.model.infer(
                    image=image,
                    prompt=prompt,
                    tokenizer=self.tokenizer,
                    test_compress=False,
                    **params
                )
            
            return result
            
        except Exception as e:
            print(f"[DeepSeek-OCR] Error during inference: {e}")
            return f"[OCR Error: {str(e)}]"
    
    def extract_text_from_pdf(
        self, 
        pdf_bytes: bytes,
        force_ocr: bool = False,
        prompt: str = None,
        **kwargs
    ) -> str:
        """
        Extract text from PDF (intelligently chooses method)
        
        Args:
            pdf_bytes: PDF file as bytes
            force_ocr: Force OCR even if text-based
            prompt: Custom prompt for OCR
            **kwargs: Additional inference parameters
            
        Returns:
            Extracted text as string
        """
        try:
            # Check if text-based PDF (unless forcing OCR)
            if not force_ocr and self._is_text_based_pdf(pdf_bytes):
                print("[DeepSeek-OCR] Text-based PDF detected - extracting directly")
                return self._extract_text_from_text_pdf(pdf_bytes)
            
            # Use OCR for scanned PDFs
            print("[DeepSeek-OCR] Scanned PDF detected - running OCR")
            self._check_model_loaded()
            
            # Convert to images
            images = self._pdf_to_images(pdf_bytes)
            
            if not images:
                return "Error: Could not convert PDF to images"
            
            # Run OCR on each page
            results = []
            for i, image in enumerate(images, 1):
                print(f"[DeepSeek-OCR] Processing page {i}/{len(images)}...")
                result = self._run_ocr_on_image(image, prompt, **kwargs)
                results.append(f"--- Page {i} ---\n{result}")
            
            return "\n\n".join(results)
            
        except Exception as e:
            print(f"[DeepSeek-OCR] Error processing PDF: {e}")
            return ""
    
    def extract_text_from_image(
        self,
        image_bytes: bytes,
        prompt: str = None,
        **kwargs
    ) -> str:
        """
        Extract text from image
        
        Args:
            image_bytes: Image file as bytes
            prompt: Custom prompt for OCR
            **kwargs: Additional inference parameters
            
        Returns:
            Extracted text
        """
        try:
            print("[DeepSeek-OCR] Processing image...")
            self._check_model_loaded()
            
            result = self._run_ocr_on_image(image_bytes, prompt, **kwargs)
            return result
            
        except Exception as e:
            print(f"[DeepSeek-OCR] Error processing image: {e}")
            return ""
    
    def unload_model(self):
        """Unload model to free memory"""
        if self.is_loaded:
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            self.is_loaded = False
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            print("[DeepSeek-OCR] Model unloaded")


# Singleton instance
_deepseek_ocr_instance = None

def get_deepseek_ocr(auto_load: bool = False) -> DeepSeekOCRService:
    """
    Get or create singleton DeepSeek-OCR instance
    
    Args:
        auto_load: If True, load model immediately
        
    Returns:
        DeepSeekOCRService instance
    """
    global _deepseek_ocr_instance
    
    if _deepseek_ocr_instance is None:
        _deepseek_ocr_instance = DeepSeekOCRService()
        
        if auto_load:
            _deepseek_ocr_instance.load_model()
    
    return _deepseek_ocr_instance


# Backward-compatible function for existing code
def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    Backward-compatible function for existing pdf_service.py
    
    Args:
        pdf_bytes: PDF file as bytes
        
    Returns:
        Extracted text
    """
    ocr = get_deepseek_ocr()
    return ocr.extract_text_from_pdf(pdf_bytes)