"""
Response generation module for RAG system.
Currently uses template-based generation; will integrate LLM in later phases.
"""

from typing import List, Dict, Optional
from src.utils.logger import log


class ResponseGenerator:
    """
    Generates responses based on retrieved documents.
    Phase 1: Template-based responses
    Later phases: LLM-based generation with citations
    """
    
    def __init__(self):
        pass
    
    def generate_response(
        self,
        query: str,
        retrieved_docs: List[Dict],
        include_sources: bool = True
    ) -> Dict:
        """
        Generate a response from retrieved documents.
        
        Args:
            query: User query
            retrieved_docs: List of retrieved document chunks
            include_sources: Include source information
            
        Returns:
            Dictionary with response and metadata
        """
        if not retrieved_docs:
            return {
                'answer': "I couldn't find relevant information to answer your query.",
                'sources': [],
                'confidence': 0.0
            }
        
        # Extract text from top documents
        contexts = [doc['text'] for doc in retrieved_docs[:3]]
        
        # Build response (template-based for Phase 1)
        response = self._build_template_response(query, contexts, retrieved_docs)
        
        # Add sources
        sources = []
        if include_sources:
            sources = self._format_sources(retrieved_docs)
        
        # Calculate confidence
        confidence = self._calculate_confidence(retrieved_docs)
        
        return {
            'answer': response,
            'sources': sources,
            'confidence': confidence,
            'num_sources': len(retrieved_docs)
        }
    
    def _build_template_response(
        self,
        query: str,
        contexts: List[str],
        docs: List[Dict]
    ) -> str:
        """Build a template-based response."""
        
        # For Phase 1, we'll create a summary from top chunks
        response_parts = [
            f"Based on the medical literature, here's what I found regarding: '{query}'\n"
        ]
        
        for i, (context, doc) in enumerate(zip(contexts, docs[:3]), 1):
            # Extract key sentence or use first part
            snippet = context[:300] + "..." if len(context) > 300 else context
            
            section = doc.get('section', 'document')
            doc_id = doc.get('document_id', 'unknown')
            
            response_parts.append(
                f"\n{i}. From {section} (Document: {doc_id}):\n{snippet}\n"
            )
        
        response_parts.append(
            "\nNote: This is a Phase 1 template response. "
            "LLM-based synthesis will be added in later phases."
        )
        
        return "".join(response_parts)
    
    def _format_sources(self, docs: List[Dict]) -> List[Dict]:
        """Format source information."""
        sources = []
        
        for doc in docs:
            metadata = doc.get('metadata', {})
            sources.append({
                'document_id': doc.get('document_id'),
                'title': metadata.get('title', 'Unknown'),
                'section': doc.get('section'),
                'score': doc.get('score', 0.0),
                'chunk_id': doc.get('chunk_id')
            })
        
        return sources
    
    def _calculate_confidence(self, docs: List[Dict]) -> float:
        """
        Calculate confidence score based on retrieval scores.
        """
        if not docs:
            return 0.0
        
        # Average of top 3 scores
        top_scores = [doc.get('score', 0.0) for doc in docs[:3]]
        confidence = sum(top_scores) / len(top_scores) if top_scores else 0.0
        
        return round(confidence, 3)
    
    def generate_summary(self, documents: List[Dict]) -> str:
        """Generate a summary from multiple documents."""
        if not documents:
            return "No documents to summarize."
        
        summary_parts = [
            "Summary of retrieved documents:\n"
        ]
        
        for i, doc in enumerate(documents[:5], 1):
            text = doc['text']
            snippet = text[:200] + "..." if len(text) > 200 else text
            summary_parts.append(f"\n{i}. {snippet}")
        
        return "".join(summary_parts)