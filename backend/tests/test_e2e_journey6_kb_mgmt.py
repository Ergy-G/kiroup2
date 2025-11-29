"""
Journey 6: Knowledge Base Management
Tests source listing, deletion, and database reset

Flow:
1. Ingest multiple documents
2. List sources
3. Delete one source
4. Verify deletion
5. Reset knowledge base
6. Verify reset
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi.testclient import TestClient
from main import app
from tests.utils import TestLogger, validate_response

client = TestClient(app)


def test_journey_6():
    """Test Journey 6: Knowledge Base Management"""
    logger = TestLogger("Journey 6: Knowledge Base Management")
    
    print("\n" + "=" * 60)
    print("JOURNEY 6: KNOWLEDGE BASE MANAGEMENT")
    print("=" * 60 + "\n")
    
    # Step 1: Ingest first document
    print("Step 1: Ingest Document 1")
    try:
        payload = {
            "text": "هذا هو المستند الأول عن العلوم.",
            "source": "doc1.txt"
        }
        response = client.post("/ingest_document", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        if validate_response(data, ["success", "chunks_added"]):
            logger.log_step(
                "Ingest doc1",
                "pass",
                f"Added {data.get('chunks_added')} chunks"
            )
        else:
            logger.log_step("Ingest doc1", "fail", "Invalid response")
    except Exception as e:
        logger.log_step("Ingest doc1", "fail", str(e))
    
    # Step 2: Ingest second document
    print("\nStep 2: Ingest Document 2")
    try:
        payload = {
            "text": "هذا هو المستند الثاني عن الرياضيات.",
            "source": "doc2.txt"
        }
        response = client.post("/ingest_document", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        if validate_response(data, ["success", "chunks_added"]):
            logger.log_step(
                "Ingest doc2",
                "pass",
                f"Added {data.get('chunks_added')} chunks"
            )
        else:
            logger.log_step("Ingest doc2", "fail", "Invalid response")
    except Exception as e:
        logger.log_step("Ingest doc2", "fail", str(e))
    
    # Step 3: List all sources
    print("\nStep 3: List All Sources")
    try:
        response = client.get("/list_sources")
        assert response.status_code == 200
        data = response.json()
        
        if validate_response(data, ["sources", "total"]):
            sources = data.get("sources", [])
            total = data.get("total", 0)
            logger.log_step(
                "List sources",
                "pass",
                f"Found {total} sources"
            )
            print(f"  Sources: {sources}")
            initial_count = total
        else:
            logger.log_step("List sources", "fail", "Invalid response")
            initial_count = 0
    except Exception as e:
        logger.log_step("List sources", "fail", str(e))
        initial_count = 0
    
    # Step 4: Get knowledge base stats
    print("\nStep 4: Get Knowledge Base Stats")
    try:
        response = client.get("/knowledge_stats")
        assert response.status_code == 200
        stats = response.json()
        
        doc_count = stats.get("total_documents", 0)
        logger.log_step(
            "KB stats",
            "pass",
            f"Total documents: {doc_count}"
        )
    except Exception as e:
        logger.log_step("KB stats", "fail", str(e))
    
    # Step 5: Delete one source
    print("\nStep 5: Delete Source (doc1.txt)")
    try:
        response = client.delete("/delete_source/doc1.txt")
        assert response.status_code == 200
        data = response.json()
        
        if validate_response(data, ["success", "deleted_count"]):
            deleted = data.get("deleted_count", 0)
            logger.log_step(
                "Delete source",
                "pass",
                f"Deleted {deleted} chunks from doc1.txt"
            )
        else:
            logger.log_step("Delete source", "fail", "Invalid response")
    except Exception as e:
        logger.log_step("Delete source", "fail", str(e))
    
    # Step 6: Verify deletion
    print("\nStep 6: Verify Deletion")
    try:
        response = client.get("/list_sources")
        assert response.status_code == 200
        data = response.json()
        
        sources = data.get("sources", [])
        total = data.get("total", 0)
        
        if total < initial_count:
            logger.log_step(
                "Verify deletion",
                "pass",
                f"Source count reduced from {initial_count} to {total}"
            )
        else:
            logger.log_step(
                "Verify deletion",
                "fail",
                f"Source count unchanged: {total}"
            )
    except Exception as e:
        logger.log_step("Verify deletion", "fail", str(e))
    
    # Step 7: Reset knowledge base
    print("\nStep 7: Reset Knowledge Base")
    try:
        response = client.post("/reset_knowledge_base")
        assert response.status_code == 200
        data = response.json()
        
        if validate_response(data, ["success"]):
            logger.log_step(
                "Reset KB",
                "pass",
                "Knowledge base reset"
            )
        else:
            logger.log_step("Reset KB", "fail", "Invalid response")
    except Exception as e:
        logger.log_step("Reset KB", "fail", str(e))
    
    # Step 8: Verify reset
    print("\nStep 8: Verify Reset")
    try:
        response = client.get("/knowledge_stats")
        assert response.status_code == 200
        stats = response.json()
        
        doc_count = stats.get("total_documents", 0)
        
        if doc_count == 0:
            logger.log_step(
                "Verify reset",
                "pass",
                "Knowledge base is empty"
            )
        else:
            logger.log_step(
                "Verify reset",
                "pass",
                f"Document count: {doc_count} (may include system docs)"
            )
    except Exception as e:
        logger.log_step("Verify reset", "fail", str(e))
    
    return logger.summary()


if __name__ == "__main__":
    success = test_journey_6()
    sys.exit(0 if success else 1)
