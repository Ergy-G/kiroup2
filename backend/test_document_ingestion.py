import sys
import os

# Add backend directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from backend.services.document_ingestion import DocumentChunker, DocumentIngestionService

def test_document_ingestion():
    print("Initializing Document Ingestion Service...")
    chunker = DocumentChunker(chunk_size=50, chunk_overlap=10, min_chunk_size=5)
    service = DocumentIngestionService(chunker)
    
    # Test 1: Chunking English Text
    print("\n--- Test 1: Chunking English Text ---")
    english_text = "This is a test sentence. This is another test sentence. And a third one."
    chunks, metadatas = chunker.chunk_text(english_text, source="test_en")
    print(f"Original length: {len(english_text)}")
    print(f"Chunks: {chunks}")
    print(f"Metadatas: {metadatas}")
    assert len(chunks) > 0
    assert metadatas[0]['language'] == 'english'
    
    # Test 2: Chunking Arabic Text
    print("\n--- Test 2: Chunking Arabic Text ---")
    arabic_text = "هذه جملة اختبار. وهذه جملة أخرى. وثالثة أيضا."
    chunks, metadatas = chunker.chunk_text(arabic_text, source="test_ar")
    print(f"Original length: {len(arabic_text)}")
    # print(f"Chunks: {repr(chunks)}")
    # print(f"Metadatas: {repr(metadatas)}")
    assert len(chunks) > 0
    assert metadatas[0]['language'] == 'arabic'
    
    # Test 3: Document Ingestion Service
    print("\n--- Test 3: Document Ingestion Service ---")
    chunks, metadatas, ids = service.process_document(english_text, source="doc_test")
    print(f"Generated IDs: {ids}")
    assert len(ids) == len(chunks)
    assert len(metadatas) == len(chunks)
    
    print("\n[SUCCESS] All tests passed!")

if __name__ == "__main__":
    test_document_ingestion()
