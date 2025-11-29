from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import shutil
import os
from typing import Optional, List, Dict

# Import existing services
from services.pdf_service import (
    extract_text_from_pdf, 
    extract_text_from_pdf_with_method,
    get_available_ocr_methods
)
from services.llm_service import process_with_ollama, chat_with_ollama
from services.voice_service import generate_tts_audio, speech_to_text

# Import RAG services
from services.vector_store import get_vector_store
from services.document_ingestion import DocumentIngestionService
from services.rag_service import get_rag_service
from services.multiQ import enhance_rag_service_with_multi_question
from services.session_manager import SessionManager

# Import DeepSeek-OCR service
try:
    from services.deepseek_OCR import get_deepseek_ocr
    DEEPSEEK_AVAILABLE = True
except ImportError:
    DEEPSEEK_AVAILABLE = False

# Import utilities
from utils import clean_text, generate_unique_filename, safe_delete_file

app = FastAPI(title="KidPot API with Advanced OCR & RAG")

# Allow CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG components on startup
vector_store = None
rag_service = None
ingestion_service = None
session_manager = None
deepseek_ocr = None

@app.on_event("startup")
async def startup_event():
    """Initialize RAG and OCR components on startup"""
    global vector_store, rag_service, ingestion_service, session_manager, deepseek_ocr
    
    print("[INFO] Initializing session manager...")
    session_manager = SessionManager()
    print(f"[INFO] Found {len(session_manager.list_sessions())} existing sessions")
    
    print("[INFO] Initializing RAG system...")
    vector_store = get_vector_store()
    rag_service = get_rag_service(vector_store)
    rag_service = enhance_rag_service_with_multi_question(rag_service)
    ingestion_service = DocumentIngestionService()
    print("[INFO] RAG system ready!")
    
    # Initialize DeepSeek-OCR (but don't load model yet - it's heavy)
    if DEEPSEEK_AVAILABLE:
        print("[INFO] DeepSeek-OCR service available (model will load on demand)")
        deepseek_ocr = get_deepseek_ocr(auto_load=False)
    else:
        print("[INFO] DeepSeek-OCR not available, using fallback OCR")

# ==================== EXISTING ENDPOINTS ====================

class ProcessRequest(BaseModel):
    text: str
    mode: str  # summary, explain, simplify

class ChatRequest(BaseModel):
    history: list
    question: str
    name: str = "صديقي"

@app.get("/")
def read_root():
    ocr_methods = get_available_ocr_methods()
    available_methods = [k for k, v in ocr_methods.items() if v['available']]
    
    return {
        "message": "Welcome to KidPot API 🎨",
        "rag_enabled": True,
        "knowledge_base_docs": vector_store.get_stats()['total_documents'] if vector_store else 0,
        "deepseek_ocr_available": DEEPSEEK_AVAILABLE,
        "available_ocr_methods": available_methods
    }

@app.post("/extract_text")
async def extract_text_endpoint(
    file: UploadFile = File(...),
    method: str = Query("auto", description="OCR method: auto, deepseek, pymupdf, tesseract")
):
    """
    Extract text from uploaded file (PDF or image)
    
    Query Parameters:
        method: "auto" (default), "deepseek", "pymupdf", or "tesseract"
    """
    try:
        print(f"[INFO] Received file upload: {file.filename}")
        content = await file.read()
        print(f"[INFO] File size: {len(content)} bytes")
        
        # Extract based on method
        if method == "auto":
            text = extract_text_from_pdf(content)
            method_used = "auto"
        else:
            text, method_used = extract_text_from_pdf_with_method(content, method)
        
        print(f"[INFO] Extracted text length: {len(text)} characters using {method_used}")
        
        return {
            "text": text,
            "method_used": method_used,
            "length": len(text)
        }
    except Exception as e:
        print(f"[ERROR] File extraction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.post("/process_text")
async def process_text_endpoint(request: ProcessRequest):
    cleaned_text = clean_text(request.text)
    print(f"[INFO] Processing mode={request.mode}, length={len(cleaned_text)}")
    result = process_with_ollama(cleaned_text, request.mode)
    return {"result": result}

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    response = chat_with_ollama(request.history, request.question, request.name)
    return {"response": response}

@app.post("/voice_to_text")
async def voice_to_text_endpoint(file: UploadFile = File(...)):
    try:
        temp_filename = generate_unique_filename("temp_in", "wav")
        with open(temp_filename, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        text = speech_to_text(temp_filename)
        safe_delete_file(temp_filename)
        return {"text": text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/text_to_voice")
async def text_to_voice_endpoint(request: ProcessRequest):
    file_path = generate_tts_audio(request.text)
    if file_path:
        return FileResponse(file_path, media_type="audio/mpeg", filename="speech.mp3")
    else:
        raise HTTPException(status_code=500, detail="TTS failed")

@app.post("/chat_voice")
async def chat_voice_endpoint(file: UploadFile = File(...)):
    try:
        temp_filename = generate_unique_filename("temp_chat", "wav")
        with open(temp_filename, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        user_text = speech_to_text(temp_filename)
        safe_delete_file(temp_filename)
            
        if not user_text:
            return {"error": "No speech detected", "user_text": ""}

        ai_response_text = chat_with_ollama([], user_text)
        audio_path = generate_tts_audio(ai_response_text)
        
        if audio_path:
            import base64
            with open(audio_path, "rb") as audio_file:
                audio_base64 = base64.b64encode(audio_file.read()).decode('utf-8')
            
            safe_delete_file(audio_path)
                
            return {
                "user_text": user_text,
                "ai_text": ai_response_text,
                "audio_base64": audio_base64
            }
            
        return {"user_text": user_text, "ai_text": ai_response_text, "error": "TTS failed"}

    except Exception as e:
        print(f"Chat Voice Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== NEW DEEPSEEK-OCR ENDPOINTS ====================

@app.post("/ocr_with_deepseek")
async def ocr_with_deepseek_endpoint(
    file: UploadFile = File(...),
    force_ocr: bool = Query(False, description="Force OCR even for text-based PDFs"),
    prompt: Optional[str] = Query(None, description="Custom OCR prompt")
):
    """
    Extract text using DeepSeek-OCR specifically
    Best for: Scanned documents, Arabic text, complex layouts
    """
    if not DEEPSEEK_AVAILABLE:
        raise HTTPException(
            status_code=503, 
            detail="DeepSeek-OCR not available. Please install required dependencies."
        )
    
    try:
        print(f"[INFO] DeepSeek-OCR processing: {file.filename}")
        content = await file.read()
        
        # Get DeepSeek-OCR instance
        ocr = get_deepseek_ocr()
        
        # Extract text
        text = ocr.extract_text_from_pdf(
            pdf_bytes=content,
            force_ocr=force_ocr,
            prompt=prompt
        )
        
        return {
            "text": text,
            "method": "deepseek-ocr",
            "length": len(text),
            "forced_ocr": force_ocr
        }
    
    except Exception as e:
        print(f"[ERROR] DeepSeek-OCR failed: {e}")
        raise HTTPException(status_code=500, detail=f"OCR Error: {str(e)}")

@app.post("/load_deepseek_model")
async def load_deepseek_model_endpoint():
    """
    Pre-load DeepSeek-OCR model (takes ~1-2 minutes)
    Call this when app starts to avoid delays later
    """
    if not DEEPSEEK_AVAILABLE:
        raise HTTPException(status_code=503, detail="DeepSeek-OCR not available")
    
    try:
        ocr = get_deepseek_ocr()
        
        if ocr.is_loaded:
            return {
                "message": "Model already loaded",
                "device": ocr.device
            }
        
        print("[INFO] Loading DeepSeek-OCR model...")
        success = ocr.load_model()
        
        if success:
            return {
                "message": "Model loaded successfully",
                "device": ocr.device
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to load model")
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/unload_deepseek_model")
async def unload_deepseek_model_endpoint():
    """
    Unload DeepSeek-OCR model to free memory
    Useful if switching between tasks
    """
    if not DEEPSEEK_AVAILABLE:
        raise HTTPException(status_code=503, detail="DeepSeek-OCR not available")
    
    try:
        ocr = get_deepseek_ocr()
        ocr.unload_model()
        
        return {"message": "Model unloaded successfully"}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/ocr_methods")
async def get_ocr_methods():
    """
    Get information about available OCR methods
    """
    methods = get_available_ocr_methods()
    
    return {
        "methods": methods,
        "recommended": "deepseek" if DEEPSEEK_AVAILABLE else "auto"
    }


# ==================== RAG ENDPOINTS ====================

class IngestRequest(BaseModel):
    text: str
    source: str
    metadata: Optional[Dict] = None

class RAGQueryRequest(BaseModel):
    question: str
    n_results: Optional[int] = 3
    filter_source: Optional[str] = None

class SearchRequest(BaseModel):
    query: str
    n_results: Optional[int] = 5
    filter_source: Optional[str] = None

@app.post("/ingest_document")
async def ingest_document_endpoint(request: IngestRequest):
    """Add a document to the knowledge base"""
    try:
        # Get session_id from request or use default
        session_id = getattr(request, 'session_id', 'default') or 'default'
        
        chunks, metadatas, ids = ingestion_service.process_document(
            text=request.text,
            source=request.source,
            metadata=request.metadata
        )
        
        if not chunks:
            raise HTTPException(status_code=400, detail="No valid chunks created from text")
        
        vector_store.add_documents(
            texts=chunks,
            metadatas=metadatas,
            ids=ids,
            session_id=session_id
        )
        
        # Update session document count
        session_manager.increment_document_count(session_id, len(chunks))
        
        return {
            "success": True,
            "message": f"تم إضافة {len(chunks)} أجزاء من {request.source}",
            "chunks_added": len(chunks),
            "source": request.source,
            "session_id": session_id
        }
    except Exception as e:
        print(f"[ERROR] Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest_pdf")
async def ingest_pdf_endpoint(
    file: UploadFile = File(...),
    metadata: Optional[str] = Form(None),
    use_deepseek: bool = Form(True),
    session_id: str = Form("default")
):
    """
    Upload and ingest a PDF into the knowledge base
    Now with DeepSeek-OCR support for better accuracy
    """
    try:
        # Extract text from PDF
        content = await file.read()
        
        if use_deepseek and DEEPSEEK_AVAILABLE:
            try:
                print("[INFO] Using DeepSeek-OCR for PDF ingestion with force_ocr=True")
                ocr = get_deepseek_ocr()
                text = ocr.extract_text_from_pdf(content, force_ocr=True)
            except Exception as e:
                print(f"[WARNING] DeepSeek-OCR failed: {e}")
                print("[INFO] Falling back to regular OCR (PyMuPDF + Tesseract)")
                text = extract_text_from_pdf(content)
        else:
            text = extract_text_from_pdf(content)
        
        if not text or len(text.strip()) < 50:
            raise HTTPException(status_code=400, detail="Could not extract text from PDF")
        
        # Parse metadata if provided
        import json
        meta_dict = json.loads(metadata) if metadata else {}
        
        # Process and ingest
        chunks, metadatas, ids = ingestion_service.process_pdf(
            pdf_text=text,
            filename=file.filename,
            additional_metadata=meta_dict
        )
        
        vector_store.add_documents(
            texts=chunks,
            metadatas=metadatas,
            ids=ids,
            session_id=session_id
        )
        
        # Update session document count
        session_manager.increment_document_count(session_id, len(chunks))
        
        return {
            "success": True,
            "message": f"تم إضافة ملف {file.filename} بنجاح",
            "chunks_added": len(chunks),
            "filename": file.filename,
            "session_id": session_id,
            "text_length": len(text),
            "ocr_method": "deepseek" if (use_deepseek and DEEPSEEK_AVAILABLE) else "fallback"
        }
    except Exception as e:
        print(f"[ERROR] PDF ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask_with_context")
async def ask_with_context_endpoint(request: RAGQueryRequest):
    """
    Ask question(s) with RAG - now supports multiple questions!
    Filters results by session_id if provided
    """
    try:
        # Get session_id from request or use None (no filtering)
        session_id = getattr(request, 'session_id', None)
        
        # Use multi-question aware method
        result = rag_service.answer_multiple_questions(
            query=request.question,
            strategy="auto",  # or pass from request
            n_results_per_question=request.n_results or 3,
            filter_source=request.filter_source,
            session_id=session_id
        )
        
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search_knowledge")
async def search_knowledge_endpoint(request: SearchRequest):
    """Search the knowledge base for relevant documents"""
    try:
        results = vector_store.search(
            query=request.query,
            n_results=request.n_results,
            filter_metadata={"source": request.filter_source} if request.filter_source else None
        )
        
        return {
            "success": True,
            "query": request.query,
            "results": [
                {
                    "text": doc,
                    "metadata": meta,
                    "similarity": 1 - dist
                }
                for doc, meta, dist in zip(
                    results['documents'],
                    results['metadatas'],
                    results['distances']
                )
            ]
        }
    except Exception as e:
        print(f"[ERROR] Search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/knowledge_stats")
async def get_knowledge_stats():
    """Get statistics about the knowledge base"""
    try:
        stats = vector_store.get_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/list_sources")
async def list_sources():
    """List all sources in the knowledge base"""
    try:
        sources = vector_store.list_sources()
        return {
            "sources": sources,
            "total": len(sources)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/delete_source/{source}")
async def delete_source(source: str):
    """Delete all documents from a specific source"""
    try:
        deleted_count = vector_store.delete_by_source(source)
        return {
            "success": True,
            "message": f"تم حذف {deleted_count} مستند من {source}",
            "deleted_count": deleted_count
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/reset_knowledge_base")
async def reset_knowledge_base():
    """Reset the entire knowledge base (USE WITH CAUTION!)"""
    try:
        success = vector_store.reset()
        if success:
            return {
                "success": True,
                "message": "تم مسح قاعدة المعرفة بالكامل"
            }
        else:
            raise HTTPException(status_code=500, detail="Reset failed")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== SESSION MANAGEMENT ENDPOINTS ====================

class SessionCreateRequest(BaseModel):
    name: str
    session_id: Optional[str] = None

@app.post("/sessions/create")
async def create_session(request: SessionCreateRequest):
    """Create a new session"""
    try:
        # Generate session_id from name if not provided
        import re
        if not request.session_id:
            session_id = re.sub(r'[^a-z0-9_-]', '_', request.name.lower())
        else:
            session_id = request.session_id
        
        session = session_manager.create_session(session_id, request.name)
        return {
            "success": True,
            "message": f"تم إنشاء الجلسة: {request.name}",
            "session": session
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions/list")
async def list_sessions():
    """List all sessions"""
    try:
        sessions = session_manager.list_sessions()
        # Update document counts from vector store
        for session in sessions:
            count = vector_store.get_session_document_count(session['id'])
            session['document_count'] = count
        return {
            "success": True,
            "sessions": sessions
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session and all its documents"""
    try:
        # Delete documents from vector store
        deleted_count = vector_store.delete_by_session(session_id)
        
        # Delete session metadata
        success = session_manager.delete_session(session_id)
        
        if success:
            return {
                "success": True,
                "message": f"تم حذف الجلسة وكل مستنداتها ({deleted_count} مستندات)",
                "deleted_count": deleted_count
            }
        else:
            raise HTTPException(status_code=404, detail="Session not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions/{session_id}/stats")
async def get_session_stats(session_id: str):
    """Get statistics for a specific session"""
    try:
        session = session_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        doc_count = vector_store.get_session_document_count(session_id)
        session['document_count'] = doc_count
        
        return {
            "success": True,
            "session": session,
            "document_count": doc_count
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions/default")
async def get_default_session():
    """Get the default session ID"""
    return {
        "success": True,
        "session_id": session_manager.get_default_session_id()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
