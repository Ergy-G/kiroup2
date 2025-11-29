"""
Vector Store Service using ChromaDB for local RAG
Supports Arabic text embeddings with sentence-transformers
Includes session-based document isolation
"""
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import uuid
from typing import List, Dict, Optional
import os

class VectorStore:
    def __init__(self, persist_directory: str = "./chroma_db"):
        """
        Initialize ChromaDB with local persistence and Arabic-compatible embeddings
        """
        print(f"[INFO] Initializing ChromaDB at {persist_directory}")
        
        # Create persistent client
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Load multilingual embedding model (supports Arabic + English)
        print("[INFO] Loading embedding model (paraphrase-multilingual-mpnet-base-v2)...")
        self.embedder = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
        print("[INFO] Embedding model loaded successfully")
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name="kidpot_knowledge",
            metadata={"description": "KidPot educational content"}
        )
        
        print(f"[INFO] Vector store initialized. Current documents: {self.collection.count()}")
    
    def add_documents(
        self, 
        texts: List[str], 
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
        session_id: str = "default"
    ) -> List[str]:
        """
        Add documents to the vector store with automatic embedding generation
        
        Args:
            texts: List of text chunks to add
            metadatas: Optional metadata for each chunk (source, page, etc.)
            ids: Optional custom IDs, will generate UUIDs if not provided
            session_id: Session ID to associate with these documents
            
        Returns:
            List of document IDs
        """
        if not texts:
            return []
        
        # Generate IDs if not provided
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in range(len(texts))]
        
        # Generate default metadata if not provided
        if metadatas is None:
            metadatas = [{"source": "unknown", "session_id": session_id} for _ in range(len(texts))]
        else:
            # Add session_id to all metadata entries
            for metadata in metadatas:
                metadata["session_id"] = session_id
        
        print(f"[INFO] Generating embeddings for {len(texts)} documents (session: {session_id})...")
        
        # Generate embeddings
        embeddings = self.embedder.encode(texts, show_progress_bar=True).tolist()
        
        # Add to ChromaDB
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"[INFO] Successfully added {len(texts)} documents to vector store (session: {session_id})")
        return ids
    
    def search(
        self, 
        query: str, 
        n_results: int = 5,
        filter_metadata: Optional[Dict] = None,
        session_id: Optional[str] = None
    ) -> Dict:
        """
        Search for relevant documents using semantic similarity
        
        Args:
            query: Search query text
            n_results: Number of results to return
            filter_metadata: Optional metadata filter (e.g., {"source": "book1.pdf"})
            session_id: Optional session ID to filter results
            
        Returns:
            Dictionary with ids, documents, distances, and metadatas
        """
        # Build filter combining session_id and custom filters
        where_filter = filter_metadata.copy() if filter_metadata else {}
        if session_id:
            where_filter["session_id"] = session_id
            print(f"[INFO] Searching in session: {session_id}")
        
        # Generate query embedding
        query_embedding = self.embedder.encode([query]).tolist()
        
        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            where=where_filter if where_filter else None
        )
        
        print(f"[INFO] Found {len(results['ids'][0])} relevant documents")
        
        return {
            'ids': results['ids'][0],
            'documents': results['documents'][0],
            'distances': results['distances'][0],
            'metadatas': results['metadatas'][0]
        }
    
    def get_document(self, doc_id: str) -> Optional[Dict]:
        """
        Retrieve a specific document by ID
        """
        results = self.collection.get(ids=[doc_id])
        if results['ids']:
            return {
                'id': results['ids'][0],
                'document': results['documents'][0],
                'metadata': results['metadatas'][0]
            }
        return None
    
    def delete_documents(self, ids: List[str]) -> bool:
        """
        Delete documents by IDs
        """
        try:
            self.collection.delete(ids=ids)
            print(f"[INFO] Deleted {len(ids)} documents")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to delete documents: {e}")
            return False
    
    def delete_by_source(self, source: str) -> int:
        """
        Delete all documents from a specific source
        """
        try:
            results = self.collection.get(where={"source": source})
            if results['ids']:
                self.collection.delete(ids=results['ids'])
                print(f"[INFO] Deleted {len(results['ids'])} documents from source: {source}")
                return len(results['ids'])
            return 0
        except Exception as e:
            print(f"[ERROR] Failed to delete by source: {e}")
            return 0
    
    def delete_by_session(self, session_id: str) -> int:
        """
        Delete all documents from a specific session
        
        Args:
            session_id: Session ID to delete documents from
            
        Returns:
            Number of documents deleted
        """
        try:
            results = self.collection.get(where={"session_id": session_id})
            if results['ids']:
                self.collection.delete(ids=results['ids'])
                print(f"[INFO] Deleted {len(results['ids'])} documents from session: {session_id}")
                return len(results['ids'])
            return 0
        except Exception as e:
            print(f"[ERROR] Failed to delete by session: {e}")
            return 0
    
    def get_session_document_count(self, session_id: str) -> int:
        """
        Get the number of documents in a session
        
        Args:
            session_id: Session ID to count documents for
            
        Returns:
            Number of documents in the session
        """
        try:
            results = self.collection.get(where={"session_id": session_id})
            return len(results['ids']) if results['ids'] else 0
        except Exception as e:
            print(f"[ERROR] Failed to get session document count: {e}")
            return 0
    
    def list_sources(self) -> List[str]:
        """
        List all unique sources in the vector store
        """
        try:
            all_docs = self.collection.get()
            sources = set()
            for metadata in all_docs['metadatas']:
                if 'source' in metadata:
                    sources.add(metadata['source'])
            return sorted(list(sources))
        except Exception as e:
            print(f"[ERROR] Failed to list sources: {e}")
            return []
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the vector store
        """
        return {
            'total_documents': self.collection.count(),
            'sources': self.list_sources(),
            'collection_name': self.collection.name
        }
    
    def reset(self) -> bool:
        """
        Reset the entire vector store (use with caution!)
        """
        try:
            self.client.delete_collection(name="kidpot_knowledge")
            self.collection = self.client.create_collection(
                name="kidpot_knowledge",
                metadata={"description": "KidPot educational content"}
            )
            print("[INFO] Vector store reset successfully")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to reset vector store: {e}")
            return False


# Singleton instance
_vector_store_instance = None

def get_vector_store() -> VectorStore:
    """
    Get or create singleton VectorStore instance
    """
    global _vector_store_instance
    if _vector_store_instance is None:
        _vector_store_instance = VectorStore()
    return _vector_store_instance
