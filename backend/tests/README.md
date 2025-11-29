# Integration Tests

This directory contains end-to-end integration tests for the KidPot API.

## Test Coverage

**Total Endpoints**: 19/19 (100%)  
**Total Journeys**: 5 (Journey 2 requires audio files)

## Running Tests

### Run All Tests
```bash
cd e:/kidpot/backend
python tests/run_all_tests.py
```

### Run Individual Journey
```bash
python tests/test_e2e_journey1_pdf_qa.py
python tests/test_e2e_journey3_multi_question.py
python tests/test_e2e_journey4_text_chat.py
python tests/test_e2e_journey5_ocr_mgmt.py
python tests/test_e2e_journey6_kb_mgmt.py
```

## Test Journeys

### Journey 1: PDF Upload → Q&A (4 endpoints)
- POST /ingest_pdf
- POST /ask_with_context
- POST /search_knowledge
- GET /knowledge_stats

### Journey 3: Multi-Question Workflow (2 endpoints)
- POST /ingest_document
- POST /ask_with_context (multi-Q strategies)

### Journey 4: Text Processing & Chat (3 endpoints)
- POST /extract_text
- POST /process_text
- POST /chat

### Journey 5: OCR Management (4 endpoints)
- POST /ocr_with_deepseek
- POST /load_deepseek_model
- POST /unload_deepseek_model
- GET /ocr_methods

### Journey 6: KB Management (3 endpoints)
- GET /list_sources
- DELETE /delete_source/{source}
- POST /reset_knowledge_base

### System Health (1 endpoint)
- GET / (tested in Journey 1)

## Requirements

```bash
pip install fastapi pytest httpx reportlab
```

## Notes

- Journey 2 (Voice → RAG → Voice) requires audio file creation and is not included
- Tests use FastAPI TestClient for API calls
- Each test is independent and can run standalone
- Tests clean up after themselves (Journey 6 resets KB)
