"""
Qdrant vector database manager for medical document storage and retrieval.
Handles collection management, indexing, and similarity search.
"""

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue, SearchParams
)
from typing import List, Dict, Optional, Tuple
import numpy as np
from uuid import uuid4
from src.config.settings import settings
from src.utils.logger import log
from src.data_processing.text_chunker import TextChunk


class QdrantManager:
    """
    Manages Qdrant vector database operations for medical documents.
    """
    
    def __init__(
        self,
        collection_name: Optional[str] = None,
        embedding_dim: Optional[int] = None,
    ):
        """
        Initialize Qdrant manager.
        
        Args:
            collection_name: Name of the collection
            embedding_dim: Dimension of embeddings
        """
        self.collection_name = collection_name or settings.qdrant_collection_name
        self.embedding_dim = embedding_dim or settings.embedding_dimension
        
        # Initialize client
        self._init_client()
        
    def _init_client(self):
        """Initialize Qdrant client."""
        if settings.is_qdrant_cloud:
            # Cloud instance
            log.info(f"Connecting to Qdrant Cloud: {settings.qdrant_url}")
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
            )
        else:
            # Local instance
            log.info(f"Connecting to local Qdrant: {settings.qdrant_host}:{settings.qdrant_port}")
            self.client = QdrantClient(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
            )
        
        log.info("Qdrant client initialized successfully")
    
    def create_collection(self, recreate: bool = False):
        """
        Create a new collection or recreate existing one.
        
        Args:
            recreate: If True, delete existing collection first
        """
        try:
            # Check if collection exists
            collections = self.client.get_collections().collections
            collection_exists = any(c.name == self.collection_name for c in collections)
            
            if collection_exists:
                if recreate:
                    log.warning(f"Deleting existing collection: {self.collection_name}")
                    self.client.delete_collection(self.collection_name)
                else:
                    log.info(f"Collection {self.collection_name} already exists")
                    return
            
            # Create new collection
            log.info(f"Creating collection: {self.collection_name}")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_dim,
                    distance=Distance.COSINE,
                )
            )
            log.info(f"Collection {self.collection_name} created successfully")
            
        except Exception as e:
            log.error(f"Failed to create collection: {e}")
            raise
    
    def index_chunks(
        self,
        chunks: List[TextChunk],
        embeddings: np.ndarray,
        batch_size: int = 100
    ):
        """
        Index text chunks with their embeddings.
        
        Args:
            chunks: List of TextChunk objects
            embeddings: Numpy array of embeddings
            batch_size: Batch size for uploading
        """
        if len(chunks) != len(embeddings):
            raise ValueError(f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings")
        
        log.info(f"Indexing {len(chunks)} chunks to Qdrant")
        
        # Prepare points
        points = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            point = PointStruct(
                id=str(uuid4()),
                vector=embedding.tolist(),
                payload={
                    'chunk_id': chunk.chunk_id,
                    'document_id': chunk.document_id,
                    'text': chunk.text,
                    'chunk_index': chunk.chunk_index,
                    'section': chunk.section,
                    'start_char': chunk.start_char,
                    'end_char': chunk.end_char,
                    'metadata': chunk.metadata,
                }
            )
            points.append(point)
        
        # Upload in batches
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )
            log.info(f"Uploaded batch {i // batch_size + 1}/{(len(points) - 1) // batch_size + 1}")
        
        log.info(f"Successfully indexed {len(chunks)} chunks")
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = None,
        filter_conditions: Optional[Dict] = None,
        score_threshold: Optional[float] = None
    ) -> List[Dict]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            filter_conditions: Optional metadata filters
            score_threshold: Minimum similarity score
            
        Returns:
            List of search results with scores and payloads
        """
        top_k = top_k or settings.top_k_retrieval
        score_threshold = score_threshold or settings.similarity_threshold
        
        # Build filter
        query_filter = None
        if filter_conditions:
            conditions = []
            for key, value in filter_conditions.items():
                conditions.append(
                    FieldCondition(
                        key=f"metadata.{key}",
                        match=MatchValue(value=value)
                    )
                )
            if conditions:
                query_filter = Filter(must=conditions)
        
        # Execute search
        try:
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding.tolist(),
                limit=top_k,
                query_filter=query_filter,
                score_threshold=score_threshold,
                with_payload=True,
                with_vectors=False
            )
            
            # Format results
            results = []
            for hit in search_result:
                results.append({
                    'id': hit.id,
                    'score': hit.score,
                    'chunk_id': hit.payload.get('chunk_id'),
                    'document_id': hit.payload.get('document_id'),
                    'text': hit.payload.get('text'),
                    'section': hit.payload.get('section'),
                    'metadata': hit.payload.get('metadata', {}),
                })
            
            log.info(f"Found {len(results)} results for query")
            return results
            
        except Exception as e:
            log.error(f"Search failed: {e}")
            raise
    
    def get_collection_info(self) -> Dict:
        """Get information about the collection."""
        try:
            info = self.client.get_collection(self.collection_name)
        
            # Safely extract info with error handling
            result = {
                'name': self.collection_name,
                'points_count': getattr(info, 'points_count', 0),
                'vectors_count': getattr(info, 'vectors_count', 0),
                'status': str(getattr(info, 'status', 'unknown')),
            }
        
            # Try to get vector size
            try:
                if hasattr(info, 'config') and hasattr(info.config, 'params'):
                    if hasattr(info.config.params, 'vectors'):
                        result['vector_size'] = info.config.params.vectors.size
                    else:
                        result['vector_size'] = self.embedding_dim
                else:
                    result['vector_size'] = self.embedding_dim
            except Exception:
                result['vector_size'] = self.embedding_dim
        
            return result
        
        except Exception as e:
            # If get_collection fails, try counting points manually
            try:
                log.warning(f"get_collection failed ({e}), trying manual count...")
                # Use scroll to count points
                points, _ = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=1,
                    with_payload=False,
                    with_vectors=False
                )
                return {
                    'name': self.collection_name,
                    'points_count': 'Available (use scroll to count)',
                    'vectors_count': 'Available',
                    'vector_size': self.embedding_dim,
                    'status': 'active'
                }
            except Exception as e2:
                log.error(f"Failed to get collection info: {e2}")
                return {
                    'name': self.collection_name,
                    'status': 'unknown'
                }
    
    def delete_collection(self):
        """Delete the collection."""
        try:
            self.client.delete_collection(self.collection_name)
            log.info(f"Deleted collection: {self.collection_name}")
        except Exception as e:
            log.error(f"Failed to delete collection: {e}")
            raise
    
    def scroll_all_points(self, batch_size: int = 100) -> List[Dict]:
        """
        Retrieve all points from the collection.
        Useful for debugging and analysis.
        """
        all_points = []
        offset = None
        
        while True:
            result = self.client.scroll(
                collection_name=self.collection_name,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            
            points, offset = result
            
            if not points:
                break
            
            all_points.extend([
                {
                    'id': p.id,
                    'payload': p.payload
                }
                for p in points
            ])
            
            if offset is None:
                break
        
        log.info(f"Retrieved {len(all_points)} total points")
        return all_points