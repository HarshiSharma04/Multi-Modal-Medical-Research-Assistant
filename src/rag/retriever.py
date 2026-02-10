"""
Advanced retrieval module for RAG system.
Implements hybrid retrieval and re-ranking strategies.
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
from src.vector_store.qdrant_manager import QdrantManager
from src.embeddings.pubmed_embedder import PubMedEmbedder
from src.utils.logger import log


class MedicalRetriever:
    """
    Advanced retriever for medical documents.
    Supports semantic search, filtering, and re-ranking.
    """
    
    def __init__(
        self,
        vector_store: QdrantManager,
        embedder: PubMedEmbedder,
    ):
        self.vector_store = vector_store
        self.embedder = embedder
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict] = None,
        rerank: bool = True,
    ) -> List[Dict]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            top_k: Number of results
            filters: Optional metadata filters
            rerank: Apply re-ranking
            
        Returns:
            List of retrieved documents with scores
        """
        log.info(f"Retrieving documents for query: {query[:100]}...")
        
        # Generate query embedding
        query_embedding = self.embedder.embed_query(query)
        
        # Initial retrieval (fetch more if re-ranking)
        initial_k = top_k * 3 if rerank else top_k
        
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=initial_k,
            filter_conditions=filters
        )
        
        # Re-rank if requested
        if rerank and len(results) > top_k:
            results = self._rerank_results(query, results, top_k)
        
        log.info(f"Retrieved {len(results)} documents")
        return results
    
    def _rerank_results(
        self,
        query: str,
        results: List[Dict],
        top_k: int
    ) -> List[Dict]:
        """
        Re-rank results using cross-encoder or other sophisticated methods.
        For now, uses a simple keyword boost + diversity.
        """
        log.info("Re-ranking results...")
        
        # Extract key medical terms from query
        query_terms = set(query.lower().split())
        
        # Score each result
        for result in results:
            text = result['text'].lower()
            
            # Keyword overlap score
            text_terms = set(text.split())
            overlap = len(query_terms & text_terms)
            keyword_score = overlap / len(query_terms) if query_terms else 0
            
            # Section importance boost
            section_boost = 0.0
            if result.get('section'):
                important_sections = ['abstract', 'conclusion', 'results']
                if result['section'].lower() in important_sections:
                    section_boost = 0.1
            
            # Combined score
            result['rerank_score'] = (
                result['score'] * 0.7 +  # Original similarity
                keyword_score * 0.2 +     # Keyword match
                section_boost             # Section importance
            )
        
        # Sort by reranked score
        results.sort(key=lambda x: x['rerank_score'], reverse=True)
        
        # Apply diversity (avoid too many chunks from same document)
        diverse_results = []
        doc_counts = {}
        max_per_doc = 2
        
        for result in results:
            doc_id = result['document_id']
            count = doc_counts.get(doc_id, 0)
            
            if count < max_per_doc:
                diverse_results.append(result)
                doc_counts[doc_id] = count + 1
            
            if len(diverse_results) >= top_k:
                break
        
        return diverse_results[:top_k]
    
    def retrieve_by_document(
        self,
        document_id: str,
        top_k: int = 10
    ) -> List[Dict]:
        """
        Retrieve all chunks from a specific document.
        """
        results = self.vector_store.search(
            query_embedding=np.zeros(self.embedder.embedding_dim),  # Dummy embedding
            top_k=top_k,
            filter_conditions={'document_id': document_id}
        )
        return results
    
    def hybrid_retrieve(
        self,
        query: str,
        keywords: List[str],
        top_k: int = 5
    ) -> List[Dict]:
        """
        Hybrid retrieval combining semantic search and keyword filtering.
        """
        # Semantic retrieval
        semantic_results = self.retrieve(query, top_k=top_k * 2, rerank=False)
        
        # Filter by keywords
        filtered_results = []
        for result in semantic_results:
            text_lower = result['text'].lower()
            if any(kw.lower() in text_lower for kw in keywords):
                filtered_results.append(result)
        
        # If not enough results, fall back to semantic only
        if len(filtered_results) < top_k:
            return semantic_results[:top_k]
        
        return filtered_results[:top_k]