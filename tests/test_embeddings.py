"""
Tests for embedding generation.
"""

import pytest
import numpy as np
from src.embeddings.pubmed_embedder import PubMedEmbedder


@pytest.fixture
def embedder():
    return PubMedEmbedder()


def test_embedder_initialization(embedder):
    """Test embedder initializes correctly."""
    assert embedder is not None
    assert embedder.embedding_dim > 0
    assert embedder.model is not None
    assert embedder.tokenizer is not None


def test_embed_single_text(embedder):
    """Test embedding a single text."""
    text = "This is a test medical document about diabetes treatment."
    embedding = embedder.embed_text(text)
    
    assert isinstance(embedding, np.ndarray)
    assert embedding.shape == (embedder.embedding_dim,)
    assert not np.isnan(embedding).any()


def test_embed_multiple_texts(embedder):
    """Test embedding multiple texts."""
    texts = [
        "Diabetes is a metabolic disorder.",
        "Cancer treatment involves chemotherapy.",
        "Heart disease is a leading cause of death."
    ]
    embeddings = embedder.embed_text(texts)
    
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (len(texts), embedder.embedding_dim)
    assert not np.isnan(embeddings).any()


def test_similarity_computation(embedder):
    """Test similarity computation."""
    text1 = "Diabetes treatment with insulin"
    text2 = "Insulin therapy for diabetic patients"
    text3 = "Cancer chemotherapy protocols"
    
    emb1 = embedder.embed_text(text1)
    emb2 = embedder.embed_text(text2)
    emb3 = embedder.embed_text(text3)
    
    sim_12 = embedder.compute_similarity(emb1, emb2)
    sim_13 = embedder.compute_similarity(emb1, emb3)
    
    # Similar texts should have higher similarity
    assert sim_12 > sim_13


def test_embed_empty_text(embedder):
    """Test handling of empty text."""
    text = ""
    embedding = embedder.embed_text(text)
    assert isinstance(embedding, np.ndarray)
    assert embedding.shape == (embedder.embedding_dim,)