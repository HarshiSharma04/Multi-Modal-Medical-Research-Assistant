#!/bin/bash

echo "================================================"
echo "Medical Research Assistant - Setup Script"
echo "================================================"
echo

echo "Step 1: Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

echo
echo "Step 2: Upgrading pip..."
python -m pip install --upgrade pip

echo
echo "Step 3: Installing dependencies..."
pip install -r requirements.txt

echo
echo "Step 4: Creating .env file..."
cp .env.example .env

echo
echo "Step 5: Creating necessary directories..."
mkdir -p data/raw data/processed logs models

echo
echo "Step 6: Starting Docker services..."
docker-compose up -d

echo
echo "Waiting for services to initialize..."
sleep 30

echo
echo "Step 7: Setting up Qdrant collection..."
python scripts/setup_qdrant.py

echo
echo "================================================"
echo "Setup Complete!"
echo "================================================"
echo
echo "Next steps:"
echo "1. Add PDF files to data/raw/"
echo "2. Run: python scripts/ingest_documents.py"
echo "3. Run: python scripts/query_system.py --interactive"
echo
echo "To activate the environment in the future:"
echo "  source venv/bin/activate"
echo