"""
Tests for RAG components.
"""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock
from src.rag.retriever import MedicalRetriever
from src.rag.generator import ResponseGenerator


@pytest.fixture
def mock_vector_store():
    store = Mock()
    store.search.return_value = [
        {
            'id': '1',
            'score': 0.95,
            'chunk_id': 'doc1_chunk_0',
            'document_id': 'doc1',
            'text': 'Diabetes is treated with insulin therapy.',
            'section': 'treatment',
            'metadata': {'title': 'Diabetes Treatment Guidelines'}
        },
        {
            'id': '2',
            'score': 0.87,
            'chunk_id': 'doc1_chunk_1',
            'document_id': 'doc1',
            'text': 'Type 2 diabetes can be managed with diet and exercise.',
            'section': 'lifestyle',
            'metadata': {'title': 'Diabetes Treatment Guidelines'}
        }
    ]
    return store


@pytest.fixture
def mock_embedder():
    embedder = Mock()
    embedder.embed_query.return_value = np.random.randn(768)
    embedder.embedding_dim = 768
    return embedder


@pytest.fixture
def retriever(mock_vector_store, mock_embedder):
    return MedicalRetriever(mock_vector_store, mock_embedder)


@pytest.fixture
def generator():
    return ResponseGenerator()


def test_retriever_basic_query(retriever, mock_vector_store, mock_embedder):
    """Test basic retrieval."""
    query = "How is diabetes treated?"
    results = retriever.retrieve(query, top_k=2, rerank=False)
    
    assert len(results) == 2
    assert results[0]['score'] >= results[1]['score']
    mock_embedder.embed_query.assert_called_once_with(query)


def test_retriever_with_reranking(retriever):
    """Test retrieval with re-ranking."""
    query = "insulin therapy for diabetes"
    results = retriever.retrieve(query, top_k=2, rerank=True)
    
    assert len(results) <= 2
    assert all('rerank_score' in r for r in results)


def test_generator_with_results(generator):
    """Test response generation with results."""
    query = "What is diabetes treatment?"
    docs = [
        {
            'text': 'Diabetes is treated with insulin.',
            'document_id': 'doc1',
            'section': 'treatment',
            'score': 0.95,
            'metadata': {'title': 'Diabetes Guide'}
        }
    ]
    
    response = generator.generate_response(query, docs)
    
    assert 'answer' in response
    assert 'sources' in response
    assert 'confidence' in response
    assert response['confidence'] > 0


def test_generator_without_results(generator):
    """Test response generation without results."""
    query = "What is diabetes treatment?"
    docs = []
    
    response = generator.generate_response(query, docs)
    
    assert 'answer' in response
    assert response['confidence'] == 0.0
    assert "couldn't find" in response['answer'].lower()


def test_confidence_calculation(generator):
    """Test confidence score calculation."""
    docs = [
        {'score': 0.9},
        {'score': 0.8},
        {'score': 0.7}
    ]
    
    confidence = generator._calculate_confidence(docs)
    assert 0 <= confidence <= 1
    assert confidence == pytest.approx(0.8, abs=0.1)