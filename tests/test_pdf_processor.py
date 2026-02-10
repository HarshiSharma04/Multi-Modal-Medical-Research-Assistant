"""
Tests for PDF processor.
"""

import pytest
from pathlib import Path
from src.data_processing.pdf_processor import PDFProcessor, ProcessedDocument


@pytest.fixture
def pdf_processor():
    return PDFProcessor()


def test_pdf_processor_initialization(pdf_processor):
    """Test PDF processor initializes correctly."""
    assert pdf_processor is not None
    assert pdf_processor.supported_extensions == ['.pdf']


def test_extract_title_from_text(pdf_processor):
    """Test title extraction."""
    text = """
    A Novel Approach to Cancer Treatment
    Authors: John Doe, Jane Smith
    Department of Oncology
    """
    title = pdf_processor._extract_title_from_text(text)
    assert title is not None
    assert len(title) > 0


def test_extract_abstract(pdf_processor):
    """Test abstract extraction."""
    text = """
    Abstract: This study examines the effects of novel drug X on cancer cells.
    We found significant improvements in cell death rates.
    
    Introduction: Cancer is a major health concern...
    """
    abstract = pdf_processor._extract_abstract(text)
    assert abstract is not None
    assert "drug X" in abstract.lower()


def test_extract_doi(pdf_processor):
    """Test DOI extraction."""
    text = "This paper can be cited as DOI: 10.1234/example.2024.001"
    doi = pdf_processor._extract_doi(text)
    assert doi == "10.1234/example.2024.001"


def test_extract_sections(pdf_processor):
    """Test section extraction."""
    text = """
    Introduction
    This is the introduction section with important background.
    
    Methods
    We used the following methodology for our research.
    
    Results
    The results showed significant improvements.
    
    Discussion
    Our findings suggest that...
    """
    sections = pdf_processor._extract_sections(text)
    assert 'introduction' in sections
    assert 'methods' in sections
    assert 'results' in sections