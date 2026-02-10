"""
Document ingestion script.
Processes PDFs and indexes them into Qdrant.
"""

import sys
from pathlib import Path
from typing import List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import settings
from src.data_processing.pdf_processor import PDFProcessor
from src.data_processing.text_chunker import MedicalTextChunker
from src.embeddings.pubmed_embedder import PubMedEmbedder
from src.vector_store.qdrant_manager import QdrantManager
from src.utils.logger import log


def ingest_documents(pdf_directory: Path):
    """
    Ingest all PDFs from a directory.
    
    Args:
        pdf_directory: Directory containing PDF files
    """
    log.info("=" * 60)
    log.info("Starting Document Ingestion")
    log.info("=" * 60)
    
    # Initialize components
    log.info("Initializing components...")
    pdf_processor = PDFProcessor()
    chunker = MedicalTextChunker()
    embedder = PubMedEmbedder()
    vector_store = QdrantManager()
    
    # Ensure collection exists
    vector_store.create_collection(recreate=False)
    
    # Process PDFs
    log.info(f"Processing PDFs from: {pdf_directory}")
    processed_docs = pdf_processor.batch_process(pdf_directory)
    
    if not processed_docs:
        log.warning("No documents were processed!")
        return
    
    # Chunk documents
    log.info("Chunking documents...")
    all_chunks = []
    for doc in processed_docs:
        chunks = chunker.chunk_text(
            text=doc.content,
            document_id=doc.metadata.filename,
            metadata=doc.metadata.__dict__,
            sections=doc.sections
        )
        all_chunks.extend(chunks)
        log.info(f"  {doc.metadata.filename}: {len(chunks)} chunks")
    
    log.info(f"Total chunks created: {len(all_chunks)}")
    
    # Generate embeddings
    log.info("Generating embeddings...")
    chunk_texts = [chunk.text for chunk in all_chunks]
    embeddings = embedder.embed_documents(chunk_texts)
    
    # Index in Qdrant
    log.info("Indexing in Qdrant...")
    vector_store.index_chunks(all_chunks, embeddings)
    
    # Show statistics
    collection_info = vector_store.get_collection_info()
    log.info("=" * 60)
    log.info("✓ Ingestion completed successfully!")
    log.info(f"  Documents processed: {len(processed_docs)}")
    log.info(f"  Chunks created: {len(all_chunks)}")
    log.info(f"  Collection info: {collection_info}")
    log.info("=" * 60)


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Ingest medical documents")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=settings.raw_data_dir,
        help="Directory containing PDF files"
    )
    
    args = parser.parse_args()
    
    if not args.input_dir.exists():
        log.error(f"Input directory does not exist: {args.input_dir}")
        sys.exit(1)
    
    try:
        ingest_documents(args.input_dir)
    except Exception as e:
        log.error(f"Ingestion failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()