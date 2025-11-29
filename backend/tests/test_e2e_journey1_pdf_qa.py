"""
Journey 1: PDF Upload → Question Answering
Tests the complete pipeline from PDF ingestion to RAG-based Q&A

Flow:
1. Upload PDF → Extract Text (DeepSeek-OCR)
2. Text → Chunks (DocumentIngestion)
3. Chunks → Embeddings (VectorStore)
4. Query → Retrieve Context → Generate Answer
"""

import sys
import os
import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi.testclient import TestClient
from main import app
from tests.utils import TestLogger, validate_response, create_test_pdf_content

client = TestClient(app)


def create_test_pdf() -> bytes:
    """Create a test PDF with Arabic content"""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    
    # Add Arabic text (simplified - will be extracted by OCR)
    content = create_test_pdf_content()
    
    # Write text to PDF
    y_position = 750
    for line in content.split('\n'):
        if line.strip():
            c.drawString(100, y_position, line)
            y_position -= 20
    
    c.save()
    buffer.seek(0)
    return buffer.read()


def test_journey_1():
    """Test Journey 1: PDF Upload → Q&A"""
    logger = TestLogger("Journey 1: PDF Upload → Q&A")
    
    print("\n" + "=" * 60)
    print("JOURNEY 1: PDF UPLOAD → QUESTION ANSWERING")
    print("=" * 60 + "\n")
    
    # Step 1: Health Check
    print("Step 1: Health Check")
    try:
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        logger.log_step("Health check", "pass", f"RAG enabled: {data.get('rag_enabled')}")
    except Exception as e:
        logger.log_step("Health check", "fail", str(e))
        return logger.summary()
    
    # Step 2: Create and upload PDF
    print("\nStep 2: Upload PDF")
    try:
        pdf_bytes = create_test_pdf()
        logger.log_transformation("PDF Creation", "Arabic content", f"{len(pdf_bytes)} bytes")
        
        files = {"file": ("test_science.pdf", pdf_bytes, "application/pdf")}
        response = client.post("/ingest_pdf", files=files)
        
        assert response.status_code == 200
        data = response.json()
        
        if validate_response(data, ["success", "chunks_added", "filename"]):
            chunks_added = data.get("chunks_added", 0)
            logger.log_step(
                "PDF ingestion",
                "pass",
                f"Added {chunks_added} chunks from {data.get('filename')}"
            )
            logger.log_transformation(
                "DocumentIngestion",
                f"PDF ({len(pdf_bytes)} bytes)",
                f"{chunks_added} chunks"
            )
        else:
            logger.log_step("PDF ingestion", "fail", "Missing required fields")
            return logger.summary()
    except Exception as e:
        logger.log_step("PDF ingestion", "fail", str(e))
        return logger.summary()
    
    # Step 3: Verify knowledge base stats
    print("\nStep 3: Check Knowledge Base Stats")
    try:
        response = client.get("/knowledge_stats")
        assert response.status_code == 200
        stats = response.json()
        
        doc_count = stats.get("total_documents", 0)
        logger.log_step(
            "Knowledge base stats",
            "pass",
            f"Total documents: {doc_count}"
        )
    except Exception as e:
        logger.log_step("Knowledge base stats", "fail", str(e))
    
    # Step 4: Search for relevant chunks
    print("\nStep 4: Vector Search")
    try:
        search_payload = {
            "query": "ما هو التمثيل الضوئي؟",
            "n_results": 3
        }
        response = client.post("/search_knowledge", json=search_payload)
        assert response.status_code == 200
        data = response.json()
        
        if validate_response(data, ["success", "results"]):
            results = data.get("results", [])
            logger.log_step(
                "Vector search",
                "pass",
                f"Retrieved {len(results)} chunks"
            )
            
            # Log similarity scores
            for i, result in enumerate(results[:2], 1):
                similarity = result.get("similarity", 0)
                text_preview = result.get("text", "")[:50]
                logger.log_transformation(
                    f"Chunk {i}",
                    f"Similarity: {similarity:.3f}",
                    f"{text_preview}..."
                )
        else:
            logger.log_step("Vector search", "fail", "Invalid response")
    except Exception as e:
        logger.log_step("Vector search", "fail", str(e))
    
    # Step 5: Ask question with context
    print("\nStep 5: RAG Question Answering")
    try:
        qa_payload = {
            "question": "ما هو التمثيل الضوئي؟",
            "n_results": 3
        }
        response = client.post("/ask_with_context", json=qa_payload)
        assert response.status_code == 200
        data = response.json()
        
        if validate_response(data, ["answer", "sources"]):
            answer = data.get("answer", "")
            sources = data.get("sources", [])
            strategy = data.get("strategy", "unknown")
            
            logger.log_step(
                "RAG answer generation",
                "pass",
                f"Strategy: {strategy}, Sources: {len(sources)}"
            )
            logger.log_transformation(
                "LLM Generation",
                "Question + Context",
                f"Answer ({len(answer)} chars)"
            )
            
            print(f"\n  Question: {qa_payload['question']}")
            print(f"  Answer: {answer[:200]}...")
            print(f"  Sources: {[s.get('source') for s in sources]}")
        else:
            logger.log_step("RAG answer generation", "fail", "Missing required fields")
    except Exception as e:
        logger.log_step("RAG answer generation", "fail", str(e))
    
    # Step 6: Verify sources
    print("\nStep 6: Verify Source Tracking")
    try:
        response = client.get("/list_sources")
        assert response.status_code == 200
        data = response.json()
        
        sources = data.get("sources", [])
        logger.log_step(
            "Source tracking",
            "pass",
            f"Found {len(sources)} source(s)"
        )
    except Exception as e:
        logger.log_step("Source tracking", "fail", str(e))
    
    return logger.summary()


if __name__ == "__main__":
    success = test_journey_1()
    sys.exit(0 if success else 1)
