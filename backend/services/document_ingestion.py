"""
Document Ingestion Service - Smart text chunking for RAG
Handles Arabic and English text with semantic-aware splitting
"""
import re
from typing import List, Dict, Tuple
import hashlib
from datetime import datetime

class DocumentChunker:
    def __init__(
        self, 
        chunk_size: int = 500, 
        chunk_overlap: int = 50,
        min_chunk_size: int = 100
    ):
        """
        Initialize document chunker with configurable parameters
        
        Args:
            chunk_size: Target size for each chunk (characters)
            chunk_overlap: Overlap between chunks to preserve context
            min_chunk_size: Minimum chunk size (discard smaller chunks)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
    
    def chunk_text(self, text: str, source: str = "unknown") -> Tuple[List[str], List[Dict]]:
        """
        Split text into chunks with metadata
        
        Args:
            text: Full document text
            source: Source identifier (filename, URL, etc.)
            
        Returns:
            Tuple of (chunks, metadatas)
        """
        if not text or len(text.strip()) < self.min_chunk_size:
            return [], []
        
        # Clean text
        text = self._clean_text(text)
        
        # Split into sentences (works for both Arabic and English)
        sentences = self._split_into_sentences(text)
        
        # Group sentences into chunks
        chunks = []
        metadatas = []
        
        current_chunk = ""
        current_length = 0
        chunk_index = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            # If adding this sentence exceeds chunk_size, save current chunk
            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                metadatas.append(self._create_metadata(
                    source=source,
                    chunk_index=chunk_index,
                    text=current_chunk.strip()
                ))
                chunk_index += 1
                
                # Start new chunk with overlap
                overlap_text = self._get_overlap(current_chunk)
                current_chunk = overlap_text + " " + sentence
                current_length = len(current_chunk)
            else:
                # Add sentence to current chunk
                current_chunk += " " + sentence
                current_length += sentence_length
        
        # Add the last chunk if it's substantial
        if current_chunk.strip() and len(current_chunk.strip()) >= self.min_chunk_size:
            chunks.append(current_chunk.strip())
            metadatas.append(self._create_metadata(
                source=source,
                chunk_index=chunk_index,
                text=current_chunk.strip()
            ))
        
        print(f"[INFO] Created {len(chunks)} chunks from {len(text)} characters")
        return chunks, metadatas
    
    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove multiple newlines
        text = re.sub(r'\n+', '\n', text)
        return text.strip()
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences (Arabic and English aware)
        """
        # Split on common sentence endings for both languages
        # Arabic: ؟ (question) ، (comma) . (period)
        # English: . ? !
        sentence_endings = r'[.!?؟।]+'
        sentences = re.split(sentence_endings, text)
        
        # Filter out empty sentences and strip whitespace
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    def _get_overlap(self, chunk: str) -> str:
        """
        Get the last portion of a chunk for overlap with next chunk
        """
        if len(chunk) <= self.chunk_overlap:
            return chunk
        
        # Try to break at sentence boundary within overlap region
        overlap_text = chunk[-self.chunk_overlap:]
        
        # Find the last sentence ending in overlap region
        sentence_endings = ['.', '!', '?', '؟', '،']
        last_ending = -1
        for ending in sentence_endings:
            pos = overlap_text.rfind(ending)
            if pos > last_ending:
                last_ending = pos
        
        if last_ending > 0:
            return overlap_text[last_ending + 1:].strip()
        
        return overlap_text
    
    def _create_metadata(self, source: str, chunk_index: int, text: str) -> Dict:
        """
        Create metadata for a chunk
        """
        # Generate a unique hash for the chunk
        chunk_hash = hashlib.md5(text.encode('utf-8')).hexdigest()
        
        return {
            'source': source,
            'chunk_index': chunk_index,
            'chunk_hash': chunk_hash,
            'length': len(text),
            'timestamp': datetime.now().isoformat(),
            'language': self._detect_language(text)
        }
    
    def _detect_language(self, text: str) -> str:
        """
        Simple language detection (Arabic vs English)
        """
        # Count Arabic characters
        arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
        total_chars = len(re.findall(r'[a-zA-Z\u0600-\u06FF]', text))
        
        if total_chars == 0:
            return "unknown"
        
        arabic_ratio = arabic_chars / total_chars
        
        if arabic_ratio > 0.3:
            return "arabic"
        else:
            return "english"


class DocumentIngestionService:
    def __init__(self, chunker: DocumentChunker = None):
        """
        Initialize document ingestion service
        """
        self.chunker = chunker or DocumentChunker()
    
    def process_document(
        self, 
        text: str, 
        source: str,
        metadata: Dict = None
    ) -> Tuple[List[str], List[Dict], List[str]]:
        """
        Process a document for ingestion into vector store
        
        Args:
            text: Document text
            source: Source identifier
            metadata: Additional metadata to add to all chunks
            
        Returns:
            Tuple of (chunks, metadatas, ids)
        """
        # Chunk the document
        chunks, chunk_metadatas = self.chunker.chunk_text(text, source)
        
        # Add additional metadata if provided
        if metadata:
            for chunk_meta in chunk_metadatas:
                chunk_meta.update(metadata)
        
        # Generate IDs for chunks
        ids = [f"{source}_{meta['chunk_index']}_{meta['chunk_hash'][:8]}" 
               for meta in chunk_metadatas]
        
        return chunks, chunk_metadatas, ids
    
    def process_pdf(
        self, 
        pdf_text: str, 
        filename: str,
        additional_metadata: Dict = None
    ) -> Tuple[List[str], List[Dict], List[str]]:
        """
        Process PDF text for ingestion
        """
        metadata = {
            'document_type': 'pdf',
            'filename': filename,
            **(additional_metadata or {})
        }
        
        return self.process_document(pdf_text, filename, metadata)
    
    def process_text_file(
        self, 
        text: str, 
        filename: str,
        additional_metadata: Dict = None
    ) -> Tuple[List[str], List[Dict], List[str]]:
        """
        Process plain text file for ingestion
        """
        metadata = {
            'document_type': 'text',
            'filename': filename,
            **(additional_metadata or {})
        }
        
        return self.process_document(text, filename, metadata)


# Helper functions for quick use
def chunk_document(text: str, source: str = "unknown") -> Tuple[List[str], List[Dict]]:
    """
    Quick helper to chunk a document with default settings
    """
    chunker = DocumentChunker()
    return chunker.chunk_text(text, source)


def ingest_document(text: str, source: str, metadata: Dict = None):
    """
    Quick helper to process and prepare document for vector store
    """
    service = DocumentIngestionService()
    return service.process_document(text, source, metadata)
