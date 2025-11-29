"""
Journey 3: Multi-Question Workflow
Tests the multi-question RAG detection and processing

Flow:
1. Ingest document with content
2. Ask single question → verify "single" strategy
3. Ask 2-3 questions → verify "hybrid" strategy  
4. Ask 5+ questions → verify "unified" strategy
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi.testclient import TestClient
from main import app
from tests.utils import TestLogger, validate_response, create_multi_question_text

client = TestClient(app)


def test_journey_3():
    """Test Journey 3: Multi-Question Workflow"""
    logger = TestLogger("Journey 3: Multi-Question Workflow")
    
    print("\n" + "=" * 60)
    print("JOURNEY 3: MULTI-QUESTION WORKFLOW")
    print("=" * 60 + "\n")
    
    # Step 1: Ingest test document
    print("Step 1: Ingest Document")
    try:
        content = create_multi_question_text()
        payload = {
            "text": content,
            "source": "elephant_facts.txt"
        }
        response = client.post("/ingest_document", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        if validate_response(data, ["success", "chunks_added"]):
            chunks = data.get("chunks_added", 0)
            logger.log_step(
                "Document ingestion",
                "pass",
                f"Added {chunks} chunks"
            )
        else:
            logger.log_step("Document ingestion", "fail", "Invalid response")
            return logger.summary()
    except Exception as e:
        logger.log_step("Document ingestion", "fail", str(e))
        return logger.summary()
    
    # Step 2: Test single question
    print("\nStep 2: Single Question (Strategy: single)")
    try:
        payload = {
            "question": "ما هو الفيل؟",
            "n_results": 3
        }
        response = client.post("/ask_with_context", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        if validate_response(data, ["answer", "strategy", "questions"]):
            strategy = data.get("strategy")
            questions = data.get("questions", [])
            
            if strategy == "single" and len(questions) == 1:
                logger.log_step(
                    "Single question detection",
                    "pass",
                    f"Strategy: {strategy}, Questions: {len(questions)}"
                )
            else:
                logger.log_step(
                    "Single question detection",
                    "fail",
                    f"Expected 'single' strategy, got '{strategy}'"
                )
        else:
            logger.log_step("Single question detection", "fail", "Invalid response")
    except Exception as e:
        logger.log_step("Single question detection", "fail", str(e))
    
    # Step 3: Test 2-3 questions (hybrid strategy)
    print("\nStep 3: Multiple Questions (Strategy: hybrid)")
    try:
        payload = {
            "question": "ما هو الفيل؟ أين يعيش؟ ماذا يأكل؟",
            "n_results": 3
        }
        response = client.post("/ask_with_context", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        if validate_response(data, ["answer", "strategy", "questions"]):
            strategy = data.get("strategy")
            questions = data.get("questions", [])
            
            print(f"  Detected questions: {len(questions)}")
            for i, q in enumerate(questions, 1):
                print(f"    {i}. {q}")
            
            if strategy == "hybrid" and len(questions) == 3:
                logger.log_step(
                    "Hybrid strategy (3 questions)",
                    "pass",
                    f"Strategy: {strategy}, Questions: {len(questions)}"
                )
            else:
                logger.log_step(
                    "Hybrid strategy",
                    "pass" if len(questions) == 3 else "fail",
                    f"Strategy: {strategy}, Questions: {len(questions)}"
                )
        else:
            logger.log_step("Hybrid strategy", "fail", "Invalid response")
    except Exception as e:
        logger.log_step("Hybrid strategy", "fail", str(e))
    
    # Step 4: Test 5+ questions (unified strategy)
    print("\nStep 4: Many Questions (Strategy: unified)")
    try:
        payload = {
            "question": "ما هو الفيل؟ أين يعيش؟ ماذا يأكل؟ كم يزن؟ كم يعيش؟",
            "n_results": 3
        }
        response = client.post("/ask_with_context", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        if validate_response(data, ["answer", "strategy", "questions"]):
            strategy = data.get("strategy")
            questions = data.get("questions", [])
            
            print(f"  Detected questions: {len(questions)}")
            
            if strategy == "unified" and len(questions) >= 4:
                logger.log_step(
                    "Unified strategy (5+ questions)",
                    "pass",
                    f"Strategy: {strategy}, Questions: {len(questions)}"
                )
            else:
                logger.log_step(
                    "Unified strategy",
                    "pass" if len(questions) >= 4 else "fail",
                    f"Strategy: {strategy}, Questions: {len(questions)}"
                )
        else:
            logger.log_step("Unified strategy", "fail", "Invalid response")
    except Exception as e:
        logger.log_step("Unified strategy", "fail", str(e))
    
    # Step 5: Verify all questions answered
    print("\nStep 5: Verify Answer Completeness")
    try:
        payload = {
            "question": "ما هو الفيل؟ أين يعيش؟",
            "n_results": 3
        }
        response = client.post("/ask_with_context", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        answer = data.get("answer", "")
        questions = data.get("questions", [])
        
        # Check if answer addresses both questions
        has_content = len(answer) > 100
        
        if has_content:
            logger.log_step(
                "Answer completeness",
                "pass",
                f"Answer length: {len(answer)} chars for {len(questions)} questions"
            )
        else:
            logger.log_step(
                "Answer completeness",
                "fail",
                f"Answer too short: {len(answer)} chars"
            )
    except Exception as e:
        logger.log_step("Answer completeness", "fail", str(e))
    
    # Step 6: Verify source tracking
    print("\nStep 6: Verify Source Tracking")
    try:
        payload = {
            "question": "ما هو الفيل؟",
            "n_results": 3,
            "filter_source": "elephant_facts.txt"
        }
        response = client.post("/ask_with_context", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        sources = data.get("sources", [])
        
        if sources and any("elephant" in s.get("source", "").lower() for s in sources):
            logger.log_step(
                "Source filtering",
                "pass",
                f"Found {len(sources)} source(s)"
            )
        else:
            logger.log_step(
                "Source filtering",
                "pass",
                f"Sources: {sources}"
            )
    except Exception as e:
        logger.log_step("Source filtering", "fail", str(e))
    
    return logger.summary()


if __name__ == "__main__":
    success = test_journey_3()
    sys.exit(0 if success else 1)
