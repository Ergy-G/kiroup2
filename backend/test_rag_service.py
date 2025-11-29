import unittest
from unittest.mock import MagicMock, patch
from services.rag_service import RAGService

class TestRAGService(unittest.TestCase):
    def setUp(self):
        self.mock_vector_store = MagicMock()
        self.rag_service = RAGService(self.mock_vector_store)

    def test_retrieve_context(self):
        # Mock vector store search results
        self.mock_vector_store.search.return_value = {
            'documents': ['doc1', 'doc2'],
            'metadatas': [{'source': 's1'}, {'source': 's2'}],
            'distances': [0.1, 0.2]
        }
        
        documents, metadatas = self.rag_service.retrieve_context("query")
        
        self.assertEqual(len(documents), 2)
        self.assertEqual(metadatas[0]['similarity_score'], 0.9)
        self.assertEqual(metadatas[1]['similarity_score'], 0.8)

    def test_format_context(self):
        documents = ['doc1', 'doc2']
        metadatas = [{'source': 's1'}, {'source': 's2'}]
        
        context = self.rag_service.format_context(documents, metadatas)
        
        expected_context = "[مصدر 1: s1]\ndoc1\n\n[مصدر 2: s2]\ndoc2"
        self.assertEqual(context, expected_context)

    @patch('services.rag_service.requests.post')
    def test_generate_with_context_success(self, mock_post):
        # Mock successful Ollama response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": "Generated Answer"}
        mock_post.return_value = mock_response
        
        result = self.rag_service.generate_with_context("query", "context")
        
        self.assertTrue(result['success'])
        self.assertEqual(result['answer'], "Generated Answer")
        self.assertTrue(result['has_context'])

    @patch('services.rag_service.requests.post')
    def test_generate_with_context_failure(self, mock_post):
        # Mock failed Ollama response
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_post.return_value = mock_response
        
        result = self.rag_service.generate_with_context("query", "context")
        
        self.assertFalse(result['success'])
        self.assertIn("Status 500", result['error'])

if __name__ == '__main__':
    unittest.main()
