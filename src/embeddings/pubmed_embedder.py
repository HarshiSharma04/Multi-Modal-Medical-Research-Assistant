"""
Medical-domain embedding generation using BioBERT/PubMedBERT models.
Optimized for biomedical text understanding.
"""

import torch
from transformers import AutoTokenizer, AutoModel
from typing import List, Union, Optional
import numpy as np
from pathlib import Path
from tqdm import tqdm
from src.config.settings import settings
from src.utils.logger import log


class PubMedEmbedder:
    """
    Biomedical text embedding generator using transformer models.
    Supports batch processing and GPU acceleration.
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
    ):
        """
        Initialize the embedder.
        
        Args:
            model_name: HuggingFace model name (defaults to BioBERT)
            device: 'cuda', 'cpu', or None for auto-detection
            batch_size: Batch size for processing
        """
        self.model_name = model_name or settings.embedding_model
        self.batch_size = batch_size or settings.embedding_batch_size
        
        # Auto-detect device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        log.info(f"Initializing PubMedEmbedder with model: {self.model_name}")
        log.info(f"Using device: {self.device}")
        
        # Load model and tokenizer
        self._load_model()
        
    def _load_model(self):
        """Load the transformer model and tokenizer."""
        try:
            log.info("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=settings.models_dir
            )
            
            log.info("Loading model...")
            self.model = AutoModel.from_pretrained(
                self.model_name,
                cache_dir=settings.models_dir
            )
            
            self.model.to(self.device)
            self.model.eval()
            
            # Get embedding dimension
            self.embedding_dim = self.model.config.hidden_size
            log.info(f"Model loaded successfully. Embedding dimension: {self.embedding_dim}")
            
        except Exception as e:
            log.error(f"Failed to load model: {e}")
            raise
    
    def embed_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embeddings for text(s).
        
        Args:
            text: Single text string or list of texts
            
        Returns:
            Numpy array of embeddings (1D for single text, 2D for multiple)
        """
        # Handle single string
        if isinstance(text, str):
            text = [text]
            return_single = True
        else:
            return_single = False
        
        embeddings = []
        
        # Process in batches
        for i in tqdm(range(0, len(text), self.batch_size), desc="Generating embeddings"):
            batch = text[i:i + self.batch_size]
            batch_embeddings = self._encode_batch(batch)
            embeddings.append(batch_embeddings)
        
        # Concatenate all embeddings
        all_embeddings = np.vstack(embeddings)
        
        if return_single:
            return all_embeddings[0]
        return all_embeddings
    
    def _encode_batch(self, texts: List[str]) -> np.ndarray:
        """Encode a batch of texts into embeddings."""
        # Tokenize
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=settings.max_sequence_length,
            return_tensors='pt'
        )
        
        # Move to device
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        
        # Generate embeddings
        with torch.no_grad():
            outputs = self.model(**encoded)
            
            # Use mean pooling over token embeddings
            embeddings = self._mean_pooling(
                outputs.last_hidden_state,
                encoded['attention_mask']
            )
        
        # Move back to CPU and convert to numpy
        embeddings = embeddings.cpu().numpy()
        
        return embeddings
    
    def _mean_pooling(self, token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Apply mean pooling to token embeddings.
        
        Args:
            token_embeddings: Token-level embeddings [batch, seq_len, hidden_dim]
            attention_mask: Attention mask [batch, seq_len]
            
        Returns:
            Sentence embeddings [batch, hidden_dim]
        """
        # Expand attention mask to match embedding dimensions
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        
        # Sum embeddings where mask is 1
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
        
        # Sum of mask (number of actual tokens)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        
        # Calculate mean
        return sum_embeddings / sum_mask
    
    def embed_documents(self, documents: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Embed a list of documents with optional progress bar.
        
        Args:
            documents: List of document texts
            show_progress: Show progress bar
            
        Returns:
            2D numpy array of embeddings
        """
        log.info(f"Embedding {len(documents)} documents")
        embeddings = self.embed_text(documents)
        log.info(f"Generated embeddings with shape: {embeddings.shape}")
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query.
        
        Args:
            query: Query text
            
        Returns:
            1D numpy array embedding
        """
        return self.embed_text(query)
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            Cosine similarity score
        """
        # Normalize embeddings
        norm1 = embedding1 / (np.linalg.norm(embedding1) + 1e-9)
        norm2 = embedding2 / (np.linalg.norm(embedding2) + 1e-9)
        
        # Compute cosine similarity
        return np.dot(norm1, norm2)
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model."""
        return self.embedding_dim
    
    def save_model_info(self, filepath: Path):
        """Save model configuration information."""
        info = {
            'model_name': self.model_name,
            'embedding_dimension': self.embedding_dim,
            'device': self.device,
            'batch_size': self.batch_size,
        }
        
        import json
        with open(filepath, 'w') as f:
            json.dump(info, f, indent=2)
        
        log.info(f"Model info saved to {filepath}")


class CachedEmbedder:
    """
    Wrapper around PubMedEmbedder with caching functionality.
    Caches embeddings to disk to avoid recomputing.
    """
    
    def __init__(self, embedder: PubMedEmbedder, cache_dir: Optional[Path] = None):
        self.embedder = embedder
        self.cache_dir = cache_dir or (settings.models_dir / "embedding_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self._cache = {}
        self._load_cache()
    
    def _load_cache(self):
        """Load cached embeddings from disk."""
        cache_file = self.cache_dir / "embedding_cache.npz"
        if cache_file.exists():
            try:
                data = np.load(cache_file, allow_pickle=True)
                self._cache = dict(data)
                log.info(f"Loaded {len(self._cache)} cached embeddings")
            except Exception as e:
                log.warning(f"Failed to load cache: {e}")
    
    def _save_cache(self):
        """Save cache to disk."""
        cache_file = self.cache_dir / "embedding_cache.npz"
        try:
            np.savez(cache_file, **self._cache)
            log.info(f"Saved {len(self._cache)} embeddings to cache")
        except Exception as e:
            log.warning(f"Failed to save cache: {e}")
    
    def embed_text(self, text: Union[str, List[str]], use_cache: bool = True) -> np.ndarray:
        """Embed text with caching."""
        if isinstance(text, str):
            text_list = [text]
            return_single = True
        else:
            text_list = text
            return_single = False
        
        embeddings = []
        texts_to_embed = []
        indices_to_embed = []
        
        for i, t in enumerate(text_list):
            text_hash = hash(t)
            
            if use_cache and text_hash in self._cache:
                embeddings.append(self._cache[text_hash])
            else:
                embeddings.append(None)
                texts_to_embed.append(t)
                indices_to_embed.append(i)
        
        # Embed texts that weren't in cache
        if texts_to_embed:
            new_embeddings = self.embedder.embed_text(texts_to_embed)
            
            # Update cache and embeddings list
            for idx, embedding in zip(indices_to_embed, new_embeddings):
                text_hash = hash(text_list[idx])
                self._cache[text_hash] = embedding
                embeddings[idx] = embedding
            
            # Save cache periodically
            if len(self._cache) % 100 == 0:
                self._save_cache()
        
        result = np.array(embeddings)
        
        if return_single:
            return result[0]
        return result