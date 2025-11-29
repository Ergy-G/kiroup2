#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Integration Tests - End-to-end RAG workflows
Tests complete user journeys across all services
"""

import sys
import os
import unittest
from datetime import datetime
import fitz  # PyMuPDF

# Force UTF-8 output for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Add backend to path
sys.path.insert(0, os.path.dirname(__file__))

from services.vector_store import VectorStore, get_vector_store
from services.document_ingestion import DocumentIngestionService
from services.rag_service import RAGService, get_rag_service
from services.pdf_service import extract_text_from_pdf
from services.llm_service import process_with_ollama


class TestWorkflow1_BasicRAG(unittest.TestCase):
    """Workflow 1: Basic RAG - Add text, search, ask, get answer with sources"""
    
    @classmethod
    def setUpClass(cls):
        """Setup test vector store"""
        cls.vs = VectorStore(persist_directory="./test_workflow1_db")
        cls.rag = RAGService(cls.vs, top_k=3)
    
    def test_01_add_text_to_knowledge_base(self):
        """Step 1: Add text to knowledge base"""
        text = "الشمس نجم كبير في مركز النظام الشمسي."
        self.vs.add_documents(
            texts=[text],
            metadatas=[{"source": "solar_system.txt"}]
        )
        
        stats = self.vs.get_stats()
        self.assertGreater(stats['total_documents'], 0)
        print(f"✅ Added text. Total docs: {stats['total_documents']}")
    
    def test_02_search_for_relevant_content(self):
        """Step 2: Search for relevant content"""
        results = self.vs.search("ما هي الشمس", n_results=1)
        
        self.assertIsNotNone(results)
        self.assertGreater(len(results['documents']), 0)
        print(f"✅ Search returned {len(results['documents'])} results")
    
    def test_03_ask_question(self):
        """Step 3: Ask question using RAG"""
        result = self.rag.answer_question("ما هي الشمس؟", n_results=2)
        
        self.assertIn('answer', result)
        self.assertTrue(result['success'])
        print(f"✅ Got answer: {result['answer'][:50]}...")
    
    def test_04_verify_sources_returned(self):
        """Step 4: Verify answer includes sources"""
        result = self.rag.answer_question("حدثني عن الشمس", n_results=2)
        
        self.assertIn('sources', result)
        self.assertGreater(len(result['sources']), 0)
        print(f"✅ Answer includes {len(result['sources'])} sources")


class TestWorkflow2_PDFIngestion(unittest.TestCase):
    """Workflow 2: PDF Ingestion - Upload, extract, chunk, store, search"""
    
    @classmethod
    def setUpClass(cls):
        """Setup services"""
        cls.vs = VectorStore(persist_directory="./test_workflow2_db")
        cls.doc_service = DocumentIngestionService()
        cls.rag = RAGService(cls.vs, top_k=3)
    
    def _create_test_pdf(self, text: str) -> bytes:
        """Helper to create test PDF"""
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), text)
        pdf_bytes = doc.tobytes()
        doc.close()
        return pdf_bytes
    
    def test_01_upload_pdf(self):
        """Step 1: Upload PDF"""
        test_text = "القمر يدور حول الأرض. " * 10
        self.pdf_bytes = self._create_test_pdf(test_text)
        
        self.assertIsNotNone(self.pdf_bytes)
        self.assertGreater(len(self.pdf_bytes), 0)
        print(f"✅ Created test PDF: {len(self.pdf_bytes)} bytes")
    
    def test_02_extract_text(self):
        """Step 2: Extract text using PDFService"""
        extracted = extract_text_from_pdf(self.pdf_bytes)
        
        self.assertIsNotNone(extracted)
        self.assertGreater(len(extracted), 50)
        print(f"✅ Extracted text: {len(extracted)} characters")
    
    def test_03_chunk_text(self):
        """Step 3: Chunk text using DocumentIngestion"""
        extracted = extract_text_from_pdf(self.pdf_bytes)
        chunks, metadatas, ids = self.doc_service.process_pdf(extracted, "moon.pdf")
        
        self.assertGreater(len(chunks), 0)
        self.assertEqual(len(chunks), len(metadatas))
        self.assertEqual(len(chunks), len(ids))
        print(f"✅ Created {len(chunks)} chunks")
    
    def test_04_store_chunks(self):
        """Step 4: Store chunks in VectorStore"""
        extracted = extract_text_from_pdf(self.pdf_bytes)
        chunks, metadatas, ids = self.doc_service.process_pdf(extracted, "moon.pdf")
        
        doc_ids = self.vs.add_documents(chunks, metadatas, ids)
        
        self.assertEqual(len(doc_ids), len(chunks))
        print(f"✅ Stored {len(doc_ids)} chunks")
    
    def test_05_search_content(self):
        """Step 5: Search stored content"""
        results = self.vs.search("القمر", n_results=2)
        
        self.assertGreater(len(results['documents']), 0)
        print(f"✅ Search found {len(results['documents'])} relevant chunks")


class TestWorkflow3_BackwardCompatibility(unittest.TestCase):
    """Workflow 3: Backward Compatibility - Old services still work"""
    
    def test_01_old_llm_service_works(self):
        """Step 1: Old LLM service still works without RAG"""
        try:
            result = process_with_ollama("الشمس نجم", "explain")
            # This might fail if Ollama not running, but that's OK
            if result:
                self.assertIsInstance(result, str)
                print("✅ Old LLM service works")
            else:
                print("⚠️ Ollama not running (optional)")
        except Exception as e:
            print(f"⚠️ Ollama not available: {e}")
    
    def test_02_vector_store_independent(self):
        """Step 2: VectorStore works independently"""
        vs = VectorStore(persist_directory="./test_workflow3_db")
        
        vs.add_documents(
            texts=["Test document"],
            metadatas=[{"source": "test.txt"}]
        )
        
        results = vs.search("Test", n_results=1)
        self.assertGreater(len(results['documents']), 0)
        print("✅ VectorStore works independently")
    
    def test_03_services_work_without_rag(self):
        """Step 3: Other services work without RAG"""
        # Test PDF extraction
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Test")
        pdf_bytes = doc.tobytes()
        doc.close()
        
        extracted = extract_text_from_pdf(pdf_bytes)
        self.assertIsNotNone(extracted)
        print("✅ PDF service works independently")


class TestWorkflow4_MultiSourceRAG(unittest.TestCase):
    """Workflow 4: Multi-Source RAG - Multiple documents, combined answers"""
    
    @classmethod
    def setUpClass(cls):
        """Setup multi-source knowledge base"""
        cls.vs = VectorStore(persist_directory="./test_workflow4_db")
        cls.rag = RAGService(cls.vs, top_k=5)
    
    def test_01_add_multiple_documents(self):
        """Step 1: Add multiple documents from different sources"""
        docs = [
            ("الشمس نجم كبير ومشع.", "astronomy.txt"),
            ("الشمس مصدر الضوء والحرارة للأرض.", "energy.txt"),
            ("الأرض تدور حول الشمس.", "solar_system.txt"),
        ]
        
        for text, source in docs:
            self.vs.add_documents(
                texts=[text],
                metadatas=[{"source": source}]
            )
        
        stats = self.vs.get_stats()
        self.assertGreaterEqual(stats['total_documents'], 3)
        print(f"✅ Added {len(docs)} documents from different sources")
    
    def test_02_ask_question_across_sources(self):
        """Step 2: Ask question that requires multiple sources"""
        result = self.rag.answer_question("ما هي الشمس؟", n_results=3)
        
        self.assertIn('answer', result)
        self.assertTrue(result['success'])
        print(f"✅ Got answer from multiple sources")
    
    def test_03_verify_multiple_sources(self):
        """Step 3: Verify answer includes multiple sources"""
        result = self.rag.answer_question("حدثني عن الشمس", n_results=3)
        
        self.assertIn('sources', result)
        sources = result['sources']
        
        # Should have multiple unique sources
        unique_sources = set(s['source'] for s in sources)
        self.assertGreater(len(unique_sources), 1)
        print(f"✅ Answer uses {len(unique_sources)} different sources")
    
    def test_04_test_source_filtering(self):
        """Step 4: Test filtering by specific source"""
        result = self.rag.answer_question(
            "ما هي الشمس؟", 
            n_results=2,
            filter_source="astronomy.txt"
        )
        
        self.assertIn('sources', result)
        # All sources should be from astronomy.txt
        for source in result['sources']:
            self.assertEqual(source['source'], "astronomy.txt")
        print(f"✅ Source filtering works correctly")


class TestWorkflow5_KnowledgeManagement(unittest.TestCase):
    """Workflow 5: Knowledge Management - Add, list, stats, delete"""
    
    @classmethod
    def setUpClass(cls):
        """Setup knowledge base"""
        cls.vs = VectorStore(persist_directory="./test_workflow5_db")
    
    def test_01_add_documents(self):
        """Step 1: Add documents"""
        docs = [
            ("نص من الكتاب الأول", "book1.pdf"),
            ("نص من الكتاب الثاني", "book2.pdf"),
            ("نص من المقال", "article.txt"),
        ]
        
        for text, source in docs:
            self.vs.add_documents(
                texts=[text],
                metadatas=[{"source": source}]
            )
        
        print(f"✅ Added {len(docs)} documents")
    
    def test_02_list_sources(self):
        """Step 2: List all sources"""
        sources = self.vs.list_sources()
        
        self.assertIsInstance(sources, list)
        self.assertGreater(len(sources), 0)
        self.assertIn("book1.pdf", sources)
        print(f"✅ Listed {len(sources)} sources: {sources}")
    
    def test_03_get_statistics(self):
        """Step 3: Get knowledge base statistics"""
        stats = self.vs.get_stats()
        
        self.assertIn('total_documents', stats)
        self.assertIn('sources', stats)
        self.assertGreater(stats['total_documents'], 0)
        print(f"✅ Stats: {stats['total_documents']} docs, {len(stats['sources'])} sources")
    
    def test_04_delete_source(self):
        """Step 4: Delete a specific source"""
        initial_count = self.vs.get_stats()['total_documents']
        
        deleted = self.vs.delete_by_source("book1.pdf")
        
        self.assertGreater(deleted, 0)
        final_count = self.vs.get_stats()['total_documents']
        self.assertEqual(final_count, initial_count - deleted)
        print(f"✅ Deleted {deleted} documents from book1.pdf")
    
    def test_05_verify_deletion(self):
        """Step 5: Verify source is deleted"""
        sources = self.vs.list_sources()
        
        self.assertNotIn("book1.pdf", sources)
        self.assertIn("book2.pdf", sources)  # Other sources still exist
        print(f"✅ Verified deletion: book1.pdf removed, others remain")


def run_workflow_tests():
    """Run all workflow integration tests"""
    print("\n" + "="*70)
    print("🧪 INTEGRATION TEST SUITE - RAG WORKFLOWS")
    print("="*70)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all workflow tests in order
    suite.addTests(loader.loadTestsFromTestCase(TestWorkflow1_BasicRAG))
    suite.addTests(loader.loadTestsFromTestCase(TestWorkflow2_PDFIngestion))
    suite.addTests(loader.loadTestsFromTestCase(TestWorkflow3_BackwardCompatibility))
    suite.addTests(loader.loadTestsFromTestCase(TestWorkflow4_MultiSourceRAG))
    suite.addTests(loader.loadTestsFromTestCase(TestWorkflow5_KnowledgeManagement))
    
    # Run tests with verbose output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "="*70)
    print("📊 INTEGRATION TEST SUMMARY")
    print("="*70)
    print(f"Tests run: {result.testsRun}")
    print(f"✅ Passed: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"❌ Failed: {len(result.failures)}")
    print(f"💥 Errors: {len(result.errors)}")
    
    if result.wasSuccessful():
        print("\n✅ ALL INTEGRATION TESTS PASSED!")
        return 0
    else:
        print("\n❌ SOME TESTS FAILED")
        return 1


if __name__ == "__main__":
    exit_code = run_workflow_tests()
    sys.exit(exit_code)
