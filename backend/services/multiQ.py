"""
Enhanced RAG Service with Multi-Question Support
Handles multiple questions in one query with intelligent retrieval strategies
"""

import re
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict


class MultiQuestionRAG:
    """
    Enhanced RAG system that can handle multiple questions in one query
    """
    
    def __init__(self, vector_store, llm_service):
        """
        Initialize multi-question RAG
        
        Args:
            vector_store: VectorStore instance
            llm_service: LLM service for generation
        """
        self.vector_store = vector_store
        self.llm_service = llm_service
    
    def detect_multiple_questions(self, text: str) -> List[str]:
        """
        Detect if text contains multiple questions
        
        Args:
            text: Input text
            
        Returns:
            List of individual questions
        """
        # Split on question marks (Arabic and English)
        questions = re.split(r'[?؟]+', text)
        
        # Clean and filter
        questions = [q.strip() for q in questions if q.strip()]
        
        # If no question marks found but text is long, treat as single question
        if not questions and text:
            questions = [text]
        
        return questions
    
    def retrieve_for_question(
        self,
        question: str,
        n_results: int = 3,
        filter_metadata: Optional[Dict] = None
    ) -> Tuple[List[str], List[Dict]]:
        """
        Retrieve context for a single question
        
        Args:
            question: Single question
            n_results: Number of chunks to retrieve
            filter_metadata: Optional metadata filter
            
        Returns:
            Tuple of (documents, metadatas)
        """
        results = self.vector_store.search(
            query=question,
            n_results=n_results,
            filter_metadata=filter_metadata
        )
        
        return results.get('documents', []), results.get('metadatas', [])
    
    def deduplicate_chunks(
        self,
        all_documents: List[str],
        all_metadatas: List[Dict]
    ) -> Tuple[List[str], List[Dict]]:
        """
        Remove duplicate chunks while preserving order
        
        Args:
            all_documents: List of all retrieved documents
            all_metadatas: List of all metadata
            
        Returns:
            Deduplicated (documents, metadatas)
        """
        seen = set()
        unique_docs = []
        unique_metas = []
        
        for doc, meta in zip(all_documents, all_metadatas):
            # Create hash of document content
            doc_hash = hash(doc)
            
            if doc_hash not in seen:
                seen.add(doc_hash)
                unique_docs.append(doc)
                unique_metas.append(meta)
        
        return unique_docs, unique_metas
    
    def rank_chunks_by_relevance(
        self,
        chunks: List[str],
        metadatas: List[Dict],
        questions: List[str]
    ) -> Tuple[List[str], List[Dict]]:
        """
        Re-rank chunks based on relevance to all questions
        
        Args:
            chunks: Retrieved chunks
            metadatas: Chunk metadata
            questions: List of questions
            
        Returns:
            Re-ranked (chunks, metadatas)
        """
        # Score each chunk based on keyword overlap with questions
        scores = []
        
        for chunk in chunks:
            score = 0
            chunk_lower = chunk.lower()
            
            # Count matches with each question
            for question in questions:
                question_words = set(question.lower().split())
                
                # Count word matches
                for word in question_words:
                    if len(word) > 2:  # Skip very short words
                        score += chunk_lower.count(word)
            
            scores.append(score)
        
        # Sort by score (descending)
        sorted_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )
        
        # Reorder chunks and metadata
        ranked_chunks = [chunks[i] for i in sorted_indices]
        ranked_metas = [metadatas[i] for i in sorted_indices]
        
        return ranked_chunks, ranked_metas
    
    def answer_multiple_questions_strategy_1_unified(
        self,
        questions: List[str],
        n_results_per_question: int = 3,
        max_total_chunks: int = 10,
        filter_metadata: Optional[Dict] = None
    ) -> Dict:
        """
        STRATEGY 1: Unified Retrieval + Single Generation
        
        Retrieves chunks for each question, deduplicates, and generates one answer
        
        Args:
            questions: List of questions
            n_results_per_question: Chunks per question
            max_total_chunks: Maximum total chunks to use
            filter_metadata: Optional filter
            
        Returns:
            Dictionary with unified answer
        """
        print(f"[Multi-Q RAG] Strategy 1: Unified retrieval for {len(questions)} questions")
        
        all_documents = []
        all_metadatas = []
        
        # Retrieve for each question
        for i, question in enumerate(questions, 1):
            print(f"[Multi-Q RAG]   Retrieving for Q{i}: {question[:50]}...")
            
            docs, metas = self.retrieve_for_question(
                question,
                n_results=n_results_per_question,
                filter_metadata=filter_metadata
            )
            
            all_documents.extend(docs)
            all_metadatas.extend(metas)
        
        # Deduplicate
        unique_docs, unique_metas = self.deduplicate_chunks(
            all_documents, all_metadatas
        )
        
        print(f"[Multi-Q RAG]   Retrieved {len(all_documents)} total, {len(unique_docs)} unique chunks")
        
        # Re-rank by relevance
        ranked_docs, ranked_metas = self.rank_chunks_by_relevance(
            unique_docs, unique_metas, questions
        )
        
        # Limit to max chunks
        final_docs = ranked_docs[:max_total_chunks]
        final_metas = ranked_metas[:max_total_chunks]
        
        # Format context
        context = self._format_context(final_docs, final_metas)
        
        # Create combined prompt
        questions_text = "\n".join([f"{i}. {q}" for i, q in enumerate(questions, 1)])
        
        prompt = f"""لديك الأسئلة التالية:
{questions_text}

السياق المتاح:
{context}

أجب على جميع الأسئلة بشكل منظم ومرقم. استخدم المعلومات من السياق."""
        
        # Generate unified answer
        from services.llm_service import process_with_ollama
        
        answer = process_with_ollama(
            prompt,
            mode="explain",
            temperature=0.3,
            num_predict=1000
        )
        
        return {
            "strategy": "unified",
            "questions": questions,
            "answer": answer,
            "sources": self._extract_sources(final_metas),
            "chunks_used": len(final_docs),
            "success": True
        }
    
    def answer_multiple_questions_strategy_2_iterative(
        self,
        questions: List[str],
        n_results_per_question: int = 3,
        filter_metadata: Optional[Dict] = None
    ) -> Dict:
        """
        STRATEGY 2: Iterative Processing
        
        Retrieves and answers each question separately, then combines
        
        Args:
            questions: List of questions
            n_results_per_question: Chunks per question
            filter_metadata: Optional filter
            
        Returns:
            Dictionary with structured answers
        """
        print(f"[Multi-Q RAG] Strategy 2: Iterative processing for {len(questions)} questions")
        
        answers_list = []
        all_sources = []
        
        from services.llm_service import process_with_ollama
        
        # Process each question individually
        for i, question in enumerate(questions, 1):
            print(f"[Multi-Q RAG]   Processing Q{i}/{len(questions)}: {question[:50]}...")
            
            # Retrieve for this question
            docs, metas = self.retrieve_for_question(
                question,
                n_results=n_results_per_question,
                filter_metadata=filter_metadata
            )
            
            # Format context
            context = self._format_context(docs, metas)
            
            # Generate answer for this question
            prompt = f"""السؤال: {question}

السياق المتاح:
{context}

أجب على السؤال بناءً على السياق المتاح."""
            
            answer = process_with_ollama(
                prompt,
                mode="explain",
                temperature=0.3,
                num_predict=500
            )
            
            answers_list.append({
                "question": question,
                "answer": answer,
                "sources": self._extract_sources(metas)
            })
            
            all_sources.extend(self._extract_sources(metas))
        
        # Combine all answers
        combined_answer = self._combine_answers(answers_list)
        
        # Deduplicate sources
        unique_sources = list({s['source']: s for s in all_sources}.values())
        
        return {
            "strategy": "iterative",
            "questions": questions,
            "individual_answers": answers_list,
            "combined_answer": combined_answer,
            "sources": unique_sources,
            "success": True
        }
    
    def answer_multiple_questions_strategy_3_hybrid(
        self,
        questions: List[str],
        n_results_per_question: int = 3,
        max_total_chunks: int = 8,
        filter_metadata: Optional[Dict] = None
    ) -> Dict:
        """
        STRATEGY 3: Hybrid Approach
        
        Retrieves shared context once, but structures answer by question
        
        Args:
            questions: List of questions
            n_results_per_question: Chunks per question
            max_total_chunks: Maximum chunks in context
            filter_metadata: Optional filter
            
        Returns:
            Dictionary with hybrid answer
        """
        print(f"[Multi-Q RAG] Strategy 3: Hybrid approach for {len(questions)} questions")
        
        # Retrieve for all questions (like Strategy 1)
        all_documents = []
        all_metadatas = []
        
        for question in questions:
            docs, metas = self.retrieve_for_question(
                question,
                n_results=n_results_per_question,
                filter_metadata=filter_metadata
            )
            all_documents.extend(docs)
            all_metadatas.extend(metas)
        
        # Deduplicate and rank
        unique_docs, unique_metas = self.deduplicate_chunks(
            all_documents, all_metadatas
        )
        
        ranked_docs, ranked_metas = self.rank_chunks_by_relevance(
            unique_docs, unique_metas, questions
        )
        
        final_docs = ranked_docs[:max_total_chunks]
        final_metas = ranked_metas[:max_total_chunks]
        
        # Format context
        context = self._format_context(final_docs, final_metas)
        
        # Create structured prompt
        questions_numbered = "\n".join([f"{i}. {q}" for i, q in enumerate(questions, 1)])
        
        prompt = f"""لديك عدة أسئلة. أجب على كل سؤال بشكل منفصل ومنظم.

الأسئلة:
{questions_numbered}

السياق المتاح:
{context}

الإجابات (منظمة ومرقمة):"""
        
        from services.llm_service import process_with_ollama
        
        answer = process_with_ollama(
            prompt,
            mode="explain",
            temperature=0.3,
            num_predict=1200
        )
        
        return {
            "strategy": "hybrid",
            "questions": questions,
            "answer": answer,
            "sources": self._extract_sources(final_metas),
            "chunks_used": len(final_docs),
            "success": True
        }
    
    def answer_multi_question_auto(
        self,
        query: str,
        strategy: str = "auto",
        n_results_per_question: int = 3,
        filter_metadata: Optional[Dict] = None
    ) -> Dict:
        """
        Automatically handle single or multiple questions
        
        Args:
            query: User query (may contain multiple questions)
            strategy: "auto", "unified", "iterative", or "hybrid"
            n_results_per_question: Chunks per question
            filter_metadata: Optional filter
            
        Returns:
            Dictionary with answer(s)
        """
        # Detect questions
        questions = self.detect_multiple_questions(query)
        
        print(f"[Multi-Q RAG] Detected {len(questions)} question(s)")
        
        # Single question - use standard RAG
        if len(questions) == 1:
            print(f"[Multi-Q RAG] Single question detected, using standard RAG")
            
            docs, metas = self.retrieve_for_question(
                questions[0],
                n_results=n_results_per_question * 2,  # Get more for single Q
                filter_metadata=filter_metadata
            )
            
            context = self._format_context(docs, metas)
            
            from services.llm_service import process_with_ollama
            
            prompt = f"""السؤال: {questions[0]}

السياق المتاح:
{context}

الإجابة:"""
            
            answer = process_with_ollama(
                prompt,
                mode="explain",
                temperature=0.3
            )
            
            return {
                "strategy": "single",
                "questions": questions,
                "answer": answer,
                "sources": self._extract_sources(metas),
                "success": True
            }
        
        # Multiple questions - choose strategy
        if strategy == "auto":
            # Auto-select based on number of questions
            if len(questions) <= 3:
                strategy = "hybrid"
            else:
                strategy = "unified"
        
        # Execute chosen strategy
        if strategy == "unified":
            return self.answer_multiple_questions_strategy_1_unified(
                questions, n_results_per_question, filter_metadata=filter_metadata
            )
        
        elif strategy == "iterative":
            return self.answer_multiple_questions_strategy_2_iterative(
                questions, n_results_per_question, filter_metadata=filter_metadata
            )
        
        elif strategy == "hybrid":
            return self.answer_multiple_questions_strategy_3_hybrid(
                questions, n_results_per_question, filter_metadata=filter_metadata
            )
        
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    
    def _format_context(self, documents: List[str], metadatas: List[Dict]) -> str:
        """Format documents into context string"""
        context_parts = []
        for i, (doc, meta) in enumerate(zip(documents, metadatas), 1):
            source = meta.get('source', 'Unknown')
            context_parts.append(f"[مصدر {i}: {source}]\n{doc}")
        
        return "\n\n".join(context_parts)
    
    def _extract_sources(self, metadatas: List[Dict]) -> List[Dict]:
        """Extract unique sources from metadata"""
        sources = {}
        
        for meta in metadatas:
            source = meta.get('source', 'Unknown')
            if source not in sources:
                sources[source] = {
                    'source': source,
                    'chunk_count': 0
                }
            sources[source]['chunk_count'] += 1
        
        return list(sources.values())
    
    def _combine_answers(self, answers_list: List[Dict]) -> str:
        """Combine individual answers into one formatted response"""
        combined = []
        
        for i, item in enumerate(answers_list, 1):
            combined.append(f"**السؤال {i}:** {item['question']}")
        return "\n".join(combined)


def detect_multiple_questions(text: str) -> List[str]:
    """
    Detect if query contains multiple questions
    
    Args:
        text: User query
        
    Returns:
        List of individual questions
    """
    handler = MultiQuestionRAG(None, None)
    return handler.detect_multiple_questions(text)


def enhance_rag_service_with_multi_question(rag_service):
    """
    Enhance existing RAG service with multi-question capability
    
    Args:
        rag_service: Existing RAGService instance
        
    Returns:
        Enhanced service
    """
    # Add multi-question handler
    multi_q = MultiQuestionRAG(
        vector_store=rag_service.vector_store,
        llm_service=None  # Will use function directly
    )
    
    # Add method to RAG service with the name expected by the endpoint
    def answer_multiple_questions_wrapper(query, strategy="auto", n_results_per_question=3, filter_source=None, session_id=None):
        # Build filter metadata combining source and session
        filter_metadata = {}
        if filter_source:
            filter_metadata["source"] = filter_source
        if session_id:
            filter_metadata["session_id"] = session_id
            
        return multi_q.answer_multi_question_auto(
            query=query,
            strategy=strategy,
            n_results_per_question=n_results_per_question,
            filter_metadata=filter_metadata if filter_metadata else None
        )
    
    rag_service.answer_multiple_questions = answer_multiple_questions_wrapper
    
    return rag_service


def answer_multiple_questions(
    query: str,
    vector_store,
    strategy: str = "auto",
    n_results_per_question: int = 3
) -> Dict:
    """
    Answer query with one or more questions
    
    Args:
        query: User query
        vector_store: VectorStore instance
        strategy: "auto", "unified", "iterative", or "hybrid"
        n_results_per_question: Chunks to retrieve per question
        
    Returns:
        Dictionary with answer(s) and metadata
    """
    handler = MultiQuestionRAG(vector_store, None)
    return handler.answer_multi_question_auto(
        query,
        strategy=strategy,
        n_results_per_question=n_results_per_question
    )