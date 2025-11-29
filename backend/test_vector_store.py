import sys
import os

# Add backend directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from backend.services.vector_store import get_vector_store

def test_vector_store():
    print("Initializing Vector Store...")
    vs = get_vector_store()
    
    # Test 1: Reset
    print("\n--- Test 1: Reset ---")
    vs.reset()
    stats = vs.get_stats()
    print(f"Stats after reset: {stats}")
    assert stats['total_documents'] == 0
    
    # Test 2: Add Documents (English & Arabic)
    print("\n--- Test 2: Add Documents ---")
    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Artificial Intelligence is transforming education.",
        "الذكاء الاصطناعي يغير مستقبل التعليم.",
        "مرحبا بكم في عالم البرمجة."
    ]
    metadatas = [
        {"source": "english_test", "lang": "en"},
        {"source": "english_test", "lang": "en"},
        {"source": "arabic_test", "lang": "ar"},
        {"source": "arabic_test", "lang": "ar"}
    ]
    
    ids = vs.add_documents(texts, metadatas)
    print(f"Added IDs: {ids}")
    stats = vs.get_stats()
    print(f"Stats after add: {stats}")
    assert stats['total_documents'] == 4
    
    # Test 3: Search English
    print("\n--- Test 3: Search English ---")
    results = vs.search("AI in schools", n_results=1)
    # print(f"Search results for 'AI in schools': {repr(results['documents'])}")
    assert len(results['ids']) > 0
    
    # Test 4: Search Arabic
    print("\n--- Test 4: Search Arabic ---")
    results = vs.search("تعليم المستقبل", n_results=1)
    # print(f"Search results for 'تعليم المستقبل': {repr(results['documents'])}")
    assert len(results['ids']) > 0
    
    # Test 5: Delete by Source
    print("\n--- Test 5: Delete by Source ---")
    deleted_count = vs.delete_by_source("english_test")
    print(f"Deleted {deleted_count} documents from 'english_test'")
    stats = vs.get_stats()
    print(f"Stats after delete: {stats}")
    assert stats['total_documents'] == 2
    
    print("\n[SUCCESS] All tests passed!")

if __name__ == "__main__":
    test_vector_store()
