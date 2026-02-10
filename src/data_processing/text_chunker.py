"""
Advanced text chunking strategies for medical documents.
Implements semantic-aware chunking with overlap for better context preservation.
"""

from typing import List, Dict, Optional
from dataclasses import dataclass
import re
from src.config.settings import settings
from src.utils.logger import log


@dataclass
class TextChunk:
    """Represents a chunk of text with metadata."""
    text: str
    chunk_id: str
    document_id: str
    start_char: int
    end_char: int
    chunk_index: int
    metadata: Dict
    section: Optional[str] = None


class MedicalTextChunker:
    """
    Intelligent text chunker designed for medical research papers.
    Preserves semantic boundaries and section context.
    """
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        respect_sentence_boundary: bool = True,
        respect_section_boundary: bool = True,
    ):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.respect_sentence_boundary = respect_sentence_boundary
        self.respect_section_boundary = respect_section_boundary
        
    def chunk_text(
        self,
        text: str,
        document_id: str,
        metadata: Dict,
        sections: Optional[Dict[str, str]] = None
    ) -> List[TextChunk]:
        """
        Chunk text into semantically meaningful pieces.
        
        Args:
            text: Full document text
            document_id: Unique document identifier
            metadata: Document metadata
            sections: Optional dictionary of section name -> section text
            
        Returns:
            List of TextChunks
        """
        log.info(f"Chunking document {document_id} with {len(text)} characters")
        
        chunks = []
        
        # If we have sections, chunk each section separately
        if sections and self.respect_section_boundary:
            chunk_index = 0
            for section_name, section_text in sections.items():
                section_chunks = self._chunk_by_size(
                    section_text,
                    document_id,
                    metadata,
                    chunk_index,
                    section=section_name
                )
                chunks.extend(section_chunks)
                chunk_index += len(section_chunks)
        else:
            # Chunk entire text
            chunks = self._chunk_by_size(text, document_id, metadata, 0)
        
        log.info(f"Created {len(chunks)} chunks for document {document_id}")
        return chunks
    
    def _chunk_by_size(
        self,
        text: str,
        document_id: str,
        metadata: Dict,
        start_index: int,
        section: Optional[str] = None
    ) -> List[TextChunk]:
        """Chunk text by size with overlap."""
        chunks = []
        
        # Split into sentences if respecting boundaries
        if self.respect_sentence_boundary:
            sentences = self._split_into_sentences(text)
            current_chunk = []
            current_size = 0
            char_position = 0
            
            for sentence in sentences:
                sentence_size = len(sentence)
                
                # If adding this sentence exceeds chunk size
                if current_size + sentence_size > self.chunk_size and current_chunk:
                    # Create chunk from current sentences
                    chunk_text = " ".join(current_chunk)
                    chunks.append(
                        TextChunk(
                            text=chunk_text,
                            chunk_id=f"{document_id}_chunk_{start_index + len(chunks)}",
                            document_id=document_id,
                            start_char=char_position - current_size,
                            end_char=char_position,
                            chunk_index=start_index + len(chunks),
                            metadata=metadata,
                            section=section
                        )
                    )
                    
                    # Calculate overlap
                    overlap_size = 0
                    overlap_sentences = []
                    for sent in reversed(current_chunk):
                        if overlap_size + len(sent) <= self.chunk_overlap:
                            overlap_sentences.insert(0, sent)
                            overlap_size += len(sent)
                        else:
                            break
                    
                    current_chunk = overlap_sentences
                    current_size = overlap_size
                
                current_chunk.append(sentence)
                current_size += sentence_size
                char_position += sentence_size + 1  # +1 for space
            
            # Add remaining chunk
            if current_chunk:
                chunk_text = " ".join(current_chunk)
                chunks.append(
                    TextChunk(
                        text=chunk_text,
                        chunk_id=f"{document_id}_chunk_{start_index + len(chunks)}",
                        document_id=document_id,
                        start_char=char_position - current_size,
                        end_char=char_position,
                        chunk_index=start_index + len(chunks),
                        metadata=metadata,
                        section=section
                    )
                )
        else:
            # Simple character-based chunking
            for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
                chunk_text = text[i:i + self.chunk_size]
                chunks.append(
                    TextChunk(
                        text=chunk_text,
                        chunk_id=f"{document_id}_chunk_{start_index + len(chunks)}",
                        document_id=document_id,
                        start_char=i,
                        end_char=i + len(chunk_text),
                        chunk_index=start_index + len(chunks),
                        metadata=metadata,
                        section=section
                    )
                )
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences with medical abbreviation awareness.
        """
        # Common medical abbreviations that shouldn't split sentences
        abbreviations = [
            'Dr.', 'Mr.', 'Mrs.', 'Ms.', 'Prof.',
            'e.g.', 'i.e.', 'et al.', 'vs.',
            'Fig.', 'Table', 'Vol.', 'No.',
        ]
        
        # Protect abbreviations
        protected_text = text
        for i, abbr in enumerate(abbreviations):
            protected_text = protected_text.replace(abbr, f"__ABBR{i}__")
        
        # Split on sentence boundaries
        sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])'
        sentences = re.split(sentence_pattern, protected_text)
        
        # Restore abbreviations
        restored_sentences = []
        for sentence in sentences:
            for i, abbr in enumerate(abbreviations):
                sentence = sentence.replace(f"__ABBR{i}__", abbr)
            restored_sentences.append(sentence.strip())
        
        return [s for s in restored_sentences if s]
    
    def chunk_with_context(
        self,
        text: str,
        document_id: str,
        metadata: Dict,
        context_size: int = 100
    ) -> List[TextChunk]:
        """
        Chunk text with additional context from surrounding chunks.
        Useful for maintaining coherence across chunk boundaries.
        """
        base_chunks = self.chunk_text(text, document_id, metadata)
        
        # Add context to each chunk
        for i, chunk in enumerate(base_chunks):
            context_before = ""
            context_after = ""
            
            # Add context from previous chunk
            if i > 0:
                prev_text = base_chunks[i - 1].text
                context_before = prev_text[-context_size:] if len(prev_text) > context_size else prev_text
            
            # Add context from next chunk
            if i < len(base_chunks) - 1:
                next_text = base_chunks[i + 1].text
                context_after = next_text[:context_size] if len(next_text) > context_size else next_text
            
            # Update chunk metadata with context
            chunk.metadata['context_before'] = context_before
            chunk.metadata['context_after'] = context_after
        
        return base_chunks


class HybridChunker:
    """
    Combines multiple chunking strategies for optimal retrieval.
    Creates both fixed-size and semantic chunks.
    """
    
    def __init__(self):
        self.fixed_chunker = MedicalTextChunker(
            chunk_size=512,
            chunk_overlap=50,
            respect_sentence_boundary=True
        )
        
        self.semantic_chunker = MedicalTextChunker(
            chunk_size=1024,
            chunk_overlap=100,
            respect_sentence_boundary=True,
            respect_section_boundary=True
        )
    
    def chunk_document(
        self,
        text: str,
        document_id: str,
        metadata: Dict,
        sections: Optional[Dict[str, str]] = None
    ) -> Dict[str, List[TextChunk]]:
        """
        Create multiple chunk representations of the same document.
        
        Returns:
            Dictionary with 'fixed' and 'semantic' chunk lists
        """
        return {
            'fixed': self.fixed_chunker.chunk_text(text, document_id, metadata),
            'semantic': self.semantic_chunker.chunk_text(text, document_id, metadata, sections)
        }