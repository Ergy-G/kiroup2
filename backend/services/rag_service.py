"""
RAG Service - Retrieval-Augmented Generation
Combines vector search with Ollama LLM for context-aware responses
"""
import requests
import json
from typing import List, Dict, Optional, Tuple
from datetime import datetime

from config import LLM_MODEL_NAME, OLLAMA_URL
MODEL_NAME = LLM_MODEL_NAME

class RAGService:
    def __init__(self, vector_store, top_k: int = 3):
        """
        Initialize RAG service
        
        Args:
            vector_store: VectorStore instance
            top_k: Number of relevant documents to retrieve
        """
        self.vector_store = vector_store
        self.top_k = top_k
    
    def retrieve_context(
        self, 
        query: str, 
        n_results: int = None,
        filter_metadata: Dict = None,
        session_id: Optional[str] = None
    ) -> Tuple[List[str], List[Dict]]:
        """
        Retrieve relevant context for a query
        
        Args:
            query: User query
            n_results: Number of results (defaults to self.top_k)
            filter_metadata: Optional filter (e.g., {"source": "book1.pdf"})
            session_id: Optional session ID to filter results by
            
        Returns:
            Tuple of (relevant_texts, metadatas)
        """
        n_results = n_results or self.top_k
        
        # Search vector store with session filtering
        results = self.vector_store.search(
            query=query,
            n_results=n_results,
            filter_metadata=filter_metadata,
            session_id=session_id
        )
        
        # Extract documents and metadata
        documents = results.get('documents', [])
        metadatas = results.get('metadatas', [])
        distances = results.get('distances', [])
        
        # Add similarity scores to metadata
        for i, metadata in enumerate(metadatas):
            metadata['similarity_score'] = 1 - distances[i]  # Convert distance to similarity
        
        return documents, metadatas
    
    def format_context(self, documents: List[str], metadatas: List[Dict]) -> str:
        """
        Format retrieved documents into context string
        """
        if not documents:
            return ""
        
        context_parts = []
        for i, (doc, meta) in enumerate(zip(documents, metadatas), 1):
            source = meta.get('source', 'Unknown')
            context_parts.append(f"[مصدر {i}: {source}]\n{doc}")
        
        return "\n\n".join(context_parts)
    
    def generate_with_context(
        self, 
        query: str, 
        context: str,
        mode: str = "explain",
        temperature: float = 0.3
    ) -> Dict:
        """
        Generate response using Ollama with retrieved context
        
        Args:
            query: User query
            context: Retrieved context
            mode: Response mode (explain, summary, simplify, answer)
            temperature: LLM temperature
            
        Returns:
            Dict with response, sources, and metadata
        """
        # Build prompt with context
        prompt = self._build_rag_prompt(query, context, mode)
        
        # Call Ollama
        payload = {
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": 800,
            },
        }
        
        try:
            print(f"[RAG] Generating response for query: {query[:50]}...")
            response = requests.post(OLLAMA_URL, json=payload, timeout=90)
            
            if response.status_code == 200:
                answer = response.json().get("response", "")
                print(f"[RAG] Generated response: {len(answer)} characters")
                
                return {
                    'answer': answer,
                    'has_context': bool(context),
                    'success': True
                }
            else:
                print(f"[ERROR] Ollama returned status {response.status_code}")
                return {
                    'answer': "آسف! حصل خطأ في الاستجابة 😔",
                    'has_context': False,
                    'success': False,
                    'error': f"Status {response.status_code}"
                }
        except Exception as e:
            print(f"[ERROR] RAG generation failed: {e}")
            return {
                'answer': "في مشكلة في الاتصال! 🔌",
                'has_context': False,
                'success': False,
                'error': str(e)
            }
    
    def _build_rag_prompt(self, query: str, context: str, mode: str) -> str:
        """
        Build RAG prompt with context
        """
        base_instruction = """أنت مساعد تعليمي ذكي اسمك كيدبوت (KidPot). 
مهمتك شرح المواضيع بطريقة بسيطة وواضحة للأطفال باللهجة المصرية.

قواعد مهمة:
- اعتمد على المعلومات الموجودة في السياق المقدم
- إذا لم تجد الإجابة في السياق، قل "مش لاقي الإجابة في الملفات الموجودة"
- اشرح بطريقة بسيطة وسهلة
- استخدم أمثلة من الحياة اليومية
- كن ودود ومشجع
"""
        
        if mode == "explain":
            task = "اشرح الموضوع التالي بطريقة بسيطة:"
        elif mode == "summary":
            task = "لخص المعلومات التالية:"
        elif mode == "simplify":
            task = "بسّط الكلام ده:"
        else:  # answer mode
            task = "أجب على السؤال التالي:"
        
        if context:
            prompt = f"""{base_instruction}

السياق المتاح:
{context}

{task}
{query}

الإجابة:"""
        else:
            # Fallback if no context available
            prompt = f"""{base_instruction}

ملاحظة: مفيش سياق متاح، اجب بناءً على معرفتك العامة.

{task}
{query}

الإجابة:"""
        
        return prompt
    
    def answer_question(
        self, 
        question: str,
        n_results: int = None,
        filter_source: str = None,
        session_id: Optional[str] = None
    ) -> Dict:
        """
        Complete RAG pipeline: retrieve + generate
        
        Args:
            question: User question
            n_results: Number of context documents to retrieve
            filter_source: Optional source filter
            session_id: Optional session ID to filter by
            
        Returns:
            Dict with answer, sources, and metadata
        """
        # Build filter if source specified
        filter_metadata = {"source": filter_source} if filter_source else None
        
        # Retrieve relevant context
        documents, metadatas = self.retrieve_context(
            query=question,
            n_results=n_results,
            filter_metadata=filter_metadata,
            session_id=session_id
        )
        
        # Format context
        context = self.format_context(documents, metadatas)
        
        # Generate response
        result = self.generate_with_context(
            query=question,
            context=context,
            mode="answer"
        )
        
        # Add sources to result
        result['sources'] = [
            {
                'source': meta.get('source', 'Unknown'),
                'similarity': meta.get('similarity_score', 0),
                'chunk_index': meta.get('chunk_index', 0)
            }
            for meta in metadatas
        ]
        result['num_sources'] = len(documents)
        
        return result
    
    def explain_with_context(self, text: str, n_results: int = None, session_id: Optional[str] = None) -> Dict:
        """
        Explain text using relevant context from knowledge base
        """
        documents, metadatas = self.retrieve_context(text, n_results, session_id=session_id)
        context = self.format_context(documents, metadatas)
        
        result = self.generate_with_context(
            query=text,
            context=context,
            mode="explain"
        )
        
        result['sources'] = [meta.get('source', 'Unknown') for meta in metadatas]
        return result
    
    def summarize_with_context(self, text: str, n_results: int = None, session_id: Optional[str] = None) -> Dict:
        """
        Summarize text using relevant context
        """
        documents, metadatas = self.retrieve_context(text, n_results, session_id=session_id)
        context = self.format_context(documents, metadatas)
        
        result = self.generate_with_context(
            query=text,
            context=context,
            mode="summary"
        )
        
        result['sources'] = [meta.get('source', 'Unknown') for meta in metadatas]
        return result
    
    def simplify_with_context(self, text: str, n_results: int = None, session_id: Optional[str] = None) -> Dict:
        """
        Simplify text using relevant context
        """
        documents, metadatas = self.retrieve_context(text, n_results, session_id=session_id)
        context = self.format_context(documents, metadatas)
        
        result = self.generate_with_context(
            query=text,
            context=context,
            mode="simplify"
        )
        
        result['sources'] = [meta.get('source', 'Unknown') for meta in metadatas]
        return result


# Singleton instance
_rag_service_instance = None

def get_rag_service(vector_store=None) -> RAGService:
    """
    Get or create singleton RAGService instance
    """
    global _rag_service_instance
    if _rag_service_instance is None:
        if vector_store is None:
            raise ValueError("vector_store required for first initialization")
        _rag_service_instance = RAGService(vector_store)
    return _rag_service_instance
