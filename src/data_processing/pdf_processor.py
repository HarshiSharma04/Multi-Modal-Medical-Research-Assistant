"""
PDF processing module for extracting text and metadata from medical research papers.
Supports multiple PDF libraries for robust extraction.
"""

import fitz  # PyMuPDF
import pdfplumber
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import re
from src.utils.logger import log


@dataclass
class DocumentMetadata:
    """Metadata extracted from a research paper."""
    filename: str
    title: Optional[str] = None
    authors: List[str] = field(default_factory=list)
    abstract: Optional[str] = None
    publication_date: Optional[datetime] = None
    journal: Optional[str] = None
    doi: Optional[str] = None
    keywords: List[str] = field(default_factory=list)
    num_pages: int = 0
    file_size: int = 0
    extraction_method: str = "pymupdf"
    processed_at: datetime = field(default_factory=datetime.now)


@dataclass
class ProcessedDocument:
    """Complete processed document with text and metadata."""
    content: str
    metadata: DocumentMetadata
    page_contents: List[str]
    sections: Dict[str, str] = field(default_factory=dict)


class PDFProcessor:
    """
    Advanced PDF processor for medical research papers.
    Uses multiple extraction methods for robust text extraction.
    """
    
    def __init__(self):
        self.supported_extensions = ['.pdf']
    
    def process_pdf(self, file_path: Path) -> ProcessedDocument:
        """
        Process a PDF file and extract text and metadata.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            ProcessedDocument with extracted content and metadata
        """
        log.info(f"Processing PDF: {file_path.name}")
        
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        
        # Try PyMuPDF first (faster and better for most PDFs)
        try:
            content, page_contents, metadata = self._extract_with_pymupdf(file_path)
            metadata.extraction_method = "pymupdf"
            log.info(f"Successfully extracted {len(content)} characters using PyMuPDF")
        except Exception as e:
            log.warning(f"PyMuPDF extraction failed: {e}. Trying pdfplumber...")
            try:
                content, page_contents, metadata = self._extract_with_pdfplumber(file_path)
                metadata.extraction_method = "pdfplumber"
                log.info(f"Successfully extracted {len(content)} characters using pdfplumber")
            except Exception as e2:
                log.error(f"All extraction methods failed: {e2}")
                raise RuntimeError(f"Failed to extract PDF content: {e2}")
        
        # Extract sections
        sections = self._extract_sections(content)
        
        return ProcessedDocument(
            content=content,
            metadata=metadata,
            page_contents=page_contents,
            sections=sections
        )
    
    def _extract_with_pymupdf(self, file_path: Path) -> Tuple[str, List[str], DocumentMetadata]:
        """Extract text using PyMuPDF (fitz)."""
        doc = fitz.open(file_path)
        
        # Extract text from all pages
        page_contents = []
        full_text = []
        
        for page_num, page in enumerate(doc, 1):
            text = page.get_text("text")
            page_contents.append(text)
            full_text.append(text)
        
        content = "\n\n".join(full_text)
        
        # Extract metadata
        metadata = self._extract_metadata_pymupdf(doc, file_path)
        metadata.num_pages = len(doc)
        
        doc.close()
        
        return content, page_contents, metadata
    
    def _extract_with_pdfplumber(self, file_path: Path) -> Tuple[str, List[str], DocumentMetadata]:
        """Extract text using pdfplumber (better for tables)."""
        page_contents = []
        full_text = []
        
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    page_contents.append(text)
                    full_text.append(text)
            
            content = "\n\n".join(full_text)
            
            # Extract metadata
            metadata = self._extract_metadata_pdfplumber(pdf, file_path)
            metadata.num_pages = len(pdf.pages)
        
        return content, page_contents, metadata
    
    def _extract_metadata_pymupdf(self, doc: fitz.Document, file_path: Path) -> DocumentMetadata:
        """Extract metadata from PyMuPDF document."""
        pdf_metadata = doc.metadata
        
        metadata = DocumentMetadata(
            filename=file_path.name,
            file_size=file_path.stat().st_size,
        )
        
        # Extract basic metadata
        if pdf_metadata:
            metadata.title = pdf_metadata.get('title')
            
            # Parse authors
            author_str = pdf_metadata.get('author', '')
            if author_str:
                metadata.authors = [a.strip() for a in author_str.split(',')]
        
        # Try to extract title from first page if not in metadata
        if not metadata.title and len(doc) > 0:
            first_page_text = doc[0].get_text("text")
            metadata.title = self._extract_title_from_text(first_page_text)
        
        # Extract abstract and other info from content
        full_text = "\n".join([page.get_text("text") for page in doc])
        metadata.abstract = self._extract_abstract(full_text)
        metadata.doi = self._extract_doi(full_text)
        
        return metadata
    
    def _extract_metadata_pdfplumber(self, pdf: pdfplumber.PDF, file_path: Path) -> DocumentMetadata:
        """Extract metadata from pdfplumber PDF."""
        metadata = DocumentMetadata(
            filename=file_path.name,
            file_size=file_path.stat().st_size,
        )
        
        # pdfplumber metadata
        if pdf.metadata:
            metadata.title = pdf.metadata.get('Title')
            author_str = pdf.metadata.get('Author', '')
            if author_str:
                metadata.authors = [a.strip() for a in author_str.split(',')]
        
        # Extract from first page
        if pdf.pages:
            first_page_text = pdf.pages[0].extract_text()
            if not metadata.title:
                metadata.title = self._extract_title_from_text(first_page_text)
            
            # Extract from full text
            full_text = "\n".join([p.extract_text() or "" for p in pdf.pages])
            metadata.abstract = self._extract_abstract(full_text)
            metadata.doi = self._extract_doi(full_text)
        
        return metadata
    
    def _extract_title_from_text(self, text: str) -> Optional[str]:
        """Extract title from the first page text."""
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        # Usually title is in the first few lines and is longer
        for i, line in enumerate(lines[:10]):
            if len(line) > 30 and len(line) < 300:
                # Check if it's not a typical header/footer
                if not any(kw in line.lower() for kw in ['page', 'volume', 'issue', 'copyright']):
                    return line
        
        return lines[0] if lines else None
    
    def _extract_abstract(self, text: str) -> Optional[str]:
        """Extract abstract from paper text."""
        # Common abstract patterns
        patterns = [
            r'abstract\s*[:\-]?\s*\n(.*?)\n\s*(?:introduction|keywords|1\.|\n\n)',
            r'summary\s*[:\-]?\s*\n(.*?)\n\s*(?:introduction|keywords|1\.|\n\n)',
        ]
        
        text_lower = text.lower()
        for pattern in patterns:
            match = re.search(pattern, text_lower, re.DOTALL | re.IGNORECASE)
            if match:
                abstract = match.group(1).strip()
                # Return original case version
                start_idx = text_lower.find(abstract.lower())
                if start_idx != -1:
                    return text[start_idx:start_idx + len(abstract)].strip()
        
        return None
    
    def _extract_doi(self, text: str) -> Optional[str]:
        """Extract DOI from paper text."""
        doi_pattern = r'(?:doi|DOI)[\s:]*([10]\.\d{4,}/[^\s]+)'
        match = re.search(doi_pattern, text)
        if match:
            return match.group(1).strip()
        return None
    
    def _extract_sections(self, text: str) -> Dict[str, str]:
        """
        Extract common paper sections (Introduction, Methods, Results, etc.).
        """
        sections = {}
        
        # Common section headers in medical papers
        section_patterns = [
            (r'introduction\s*\n(.*?)(?=\n(?:methods|materials and methods|methodology|\d+\.|$))', 'introduction'),
            (r'(?:methods|materials and methods|methodology)\s*\n(.*?)(?=\n(?:results|findings|\d+\.|$))', 'methods'),
            (r'(?:results|findings)\s*\n(.*?)(?=\n(?:discussion|conclusion|\d+\.|$))', 'results'),
            (r'discussion\s*\n(.*?)(?=\n(?:conclusion|references|\d+\.|$))', 'discussion'),
            (r'conclusion\s*\n(.*?)(?=\n(?:references|acknowledgments|\d+\.|$))', 'conclusion'),
        ]
        
        text_lower = text.lower()
        for pattern, section_name in section_patterns:
            match = re.search(pattern, text_lower, re.DOTALL | re.IGNORECASE)
            if match:
                section_text = match.group(1).strip()
                # Get original case
                start_idx = text_lower.find(section_text.lower())
                if start_idx != -1:
                    sections[section_name] = text[start_idx:start_idx + len(section_text)].strip()
        
        return sections
    
    def batch_process(self, directory: Path, pattern: str = "*.pdf") -> List[ProcessedDocument]:
        """
        Process all PDF files in a directory.
        
        Args:
            directory: Directory containing PDF files
            pattern: Glob pattern for PDF files
            
        Returns:
            List of ProcessedDocuments
        """
        pdf_files = list(Path(directory).glob(pattern))
        log.info(f"Found {len(pdf_files)} PDF files in {directory}")
        
        processed_docs = []
        for pdf_file in pdf_files:
            try:
                doc = self.process_pdf(pdf_file)
                processed_docs.append(doc)
            except Exception as e:
                log.error(f"Failed to process {pdf_file.name}: {e}")
                continue
        
        log.info(f"Successfully processed {len(processed_docs)}/{len(pdf_files)} documents")
        return processed_docs