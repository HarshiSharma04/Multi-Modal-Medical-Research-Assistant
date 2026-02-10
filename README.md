# Medical Research Assistant - Multi-Modal RAG System

A comprehensive medical research assistant powered by Retrieval-Augmented Generation (RAG) for processing medical literature, extracting insights, and matching patients to clinical trials.

## 🎯 Project Overview

This system provides:
- **Multi-modal document processing**: PDFs, medical images, clinical trial data
- **Advanced RAG**: Semantic search with medical domain embeddings (BioBERT/PubMedBERT)
- **Knowledge graph integration**: Connected medical concepts and relationships
- **Clinical trial matching**: Patient-to-trial semantic similarity
- **Contradiction detection**: Identifies conflicting research findings
- **HIPAA compliance**: PII redaction and secure data handling

## 📋 Current Status: Phase 1 Complete

### Phase 1: Foundation & Document Processing ✅
- [x] PDF processing with multiple extraction strategies
- [x] Medical-aware text chunking
- [x] BioBERT embeddings with GPU acceleration
- [x] Qdrant vector database integration
- [x] Basic RAG pipeline with retrieval and generation

### Upcoming Phases
- **Phase 2**: Multi-modal processing (medical images, OCR)
- **Phase 3**: Knowledge graph with Neo4j
- **Phase 4**: Clinical trial matching
- **Phase 5**: Advanced features (temporal awareness, contradiction detection)
- **Phase 6**: HIPAA compliance and evaluation framework
- **Phase 7**: Production deployment

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Docker Desktop (for Qdrant and PostgreSQL)
- NVIDIA GPU (optional, for faster embeddings)
- 16GB RAM recommended

### Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd medical-research-assistant
```

2. **Create virtual environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Setup environment variables**
```bash
# Copy example env file
copy .env.example .env  # Windows
cp .env.example .env    # Linux/Mac

# Edit .env with your settings
```

5. **Start Docker services**
```bash
docker-compose up -d
```

Wait ~30 seconds for services to initialize.

6. **Setup Qdrant collection**
```bash
python scripts/setup_qdrant.py
```

### Usage

#### 1. Add Medical Papers

Place PDF files in `data/raw/` directory:
```bash
# Example: Download sample papers
# Place your medical research PDFs in data/raw/
```

#### 2. Ingest Documents
```bash
python scripts/ingest_documents.py --input-dir data/raw
```

This will:
- Extract text from PDFs
- Create semantic chunks
- Generate embeddings
- Index in Qdrant

#### 3. Query the System

**Interactive mode:**
```bash
python scripts/query_system.py --interactive
```

**Single query:**
```bash
python scripts/query_system.py "What are the latest treatments for diabetes?"
```

**With custom top-k:**
```bash
python scripts/query_system.py --top-k 10 "cancer immunotherapy mechanisms"
```

## 🏗️ Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                     Input Layer                              │
│  PDFs | Medical Images | Clinical Trials | Patient Records  │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                  Processing Layer                            │
│  • PDF Extraction (PyMuPDF/pdfplumber)                      │
│  • Medical Text Chunking (semantic-aware)                   │
│  • OCR & Image Processing (Phase 2)                         │
│  • Entity Extraction (Phase 3)                              │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                  Embedding Layer                             │
│  BioBERT/PubMedBERT (768-dim medical embeddings)            │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   Storage Layer                              │
│  • Qdrant (vector search)                                   │
│  • Neo4j (knowledge graph - Phase 3)                        │
│  • PostgreSQL (metadata & analytics)                        │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                  Retrieval Layer                             │
│  • Semantic Search                                          │
│  • Hybrid Retrieval                                         │
│  • Re-ranking                                               │
│  • GraphRAG (Phase 3)                                       │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                 Generation Layer                             │
│  • Template-based (Phase 1) ✓                               │
│  • LLM-based with citations (Phase 5)                       │
│  • Contradiction detection (Phase 5)                        │
└─────────────────────────────────────────────────────────────┘
```

## 📁 Project Structure
```
medical-research-assistant/
├── src/
│   ├── config/              # Configuration management
│   ├── data_processing/     # PDF & text processing
│   ├── embeddings/          # BioBERT embedding generation
│   ├── vector_store/        # Qdrant integration
│   ├── rag/                 # Retrieval & generation
│   └── utils/               # Logging & utilities
├── scripts/                 # Executable scripts
├── tests/                   # Unit tests
├── data/
│   ├── raw/                # Input PDFs
│   └── processed/          # Processed outputs
├── notebooks/              # Jupyter notebooks
├── logs/                   # Application logs
└── models/                 # Model cache
```

## 🧪 Testing

Run tests:
```bash
pytest tests/ -v
```

With coverage:
```bash
pytest tests/ -v --cov=src --cov-report=html
```

## 📊 Sample Queries
```python
# Medical treatment queries
"What are the latest treatments for Type 2 diabetes?"
"Compare efficacy of checkpoint inhibitors in melanoma"

# Mechanism queries
"How does metformin work at the molecular level?"
"Explain the mechanism of CRISPR gene editing"

# Clinical queries
"What are the side effects of chemotherapy?"
"Drug interactions between warfarin and antibiotics"

# Research queries
"Recent findings on Alzheimer's disease biomarkers"
"Novel approaches to cancer immunotherapy"
```

## 🔧 Configuration

Key settings in `.env`:
```bash
# Embedding Model
EMBEDDING_MODEL=pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb
EMBEDDING_DIMENSION=768

# Chunking
CHUNK_SIZE=512
CHUNK_OVERLAP=50

# Retrieval
TOP_K_RETRIEVAL=5
SIMILARITY_THRESHOLD=0.7

# Qdrant
QDRANT_HOST=localhost
QDRANT_PORT=6333
```

## 📈 Performance

**Phase 1 Benchmarks** (on sample dataset):

| Metric | Value |
|--------|-------|
| PDF Processing | ~2 pages/sec |
| Embedding Generation | ~50 chunks/sec (GPU) |
| Retrieval Latency | <100ms |
| End-to-end Query | <2 seconds |

## 🛠️ Development

### Code Style
```bash
# Format code
black src tests

# Lint
flake8 src tests

# Type check
mypy src
```

### Adding New Features

1. Create feature branch
2. Implement with tests
3. Run full test suite
4. Submit PR

## 🐛 Troubleshooting

### Qdrant Connection Error
```bash
# Ensure Docker is running
docker-compose ps

# Restart services
docker-compose restart qdrant
```

### CUDA Out of Memory
```bash
# Reduce batch size in .env
EMBEDDING_BATCH_SIZE=8
```

### PDF Extraction Fails
```bash
# Install system dependencies
# Windows: Handled by python-magic-bin
# Linux: sudo apt-get install libmagic1
```

## 📝 Sample Data

Download sample medical papers:
- PubMed Central: https://www.ncbi.nlm.nih.gov/pmc/
- arXiv (q-bio): https://arxiv.org/archive/q-bio
- bioRxiv: https://www.biorxiv.org/

## 🔐 Security & Compliance

- No PHI/PII stored in Phase 1
- HIPAA compliance features in Phase 6
- Local deployment option for sensitive data
- Encryption at rest (PostgreSQL)

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create feature branch
3. Add tests
4. Submit pull request

## 📄 License

MIT License - See LICENSE file

## 🙏 Acknowledgments

- BioBERT team for medical domain embeddings
- Qdrant for vector database
- Anthropic for Claude API (future phases)
- Medical research community

## 📧 Contact

For questions or issues, please open a GitHub issue.

---

**Current Version**: Phase 1 (Foundation)
**Last Updated**: 2024
**Status**: ✅ Production Ready (Phase 1)