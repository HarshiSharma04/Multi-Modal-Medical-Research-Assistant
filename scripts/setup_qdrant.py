"""
Setup script for Qdrant vector database.
Initializes collection and verifies connection.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import settings
from src.vector_store.qdrant_manager import QdrantManager
from src.utils.logger import log


def main():
    """Setup Qdrant collection."""
    log.info("=" * 60)
    log.info("Starting Qdrant Setup")
    log.info("=" * 60)
    
    try:
        # Initialize manager
        manager = QdrantManager()
        
        # Create collection
        log.info("Creating Qdrant collection...")
        manager.create_collection(recreate=True)
        
        # Verify collection
        info = manager.get_collection_info()
        log.info(f"Collection info: {info}")
        
        log.info("=" * 60)
        log.info("✓ Qdrant setup completed successfully!")
        log.info("=" * 60)
        
    except Exception as e:
        log.error(f"Setup failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()