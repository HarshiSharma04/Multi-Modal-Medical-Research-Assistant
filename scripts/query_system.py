"""
Interactive query script for the RAG system.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.embeddings.pubmed_embedder import PubMedEmbedder
from src.vector_store.qdrant_manager import QdrantManager
from src.rag.retriever import MedicalRetriever
from src.rag.generator import ResponseGenerator
from src.utils.logger import log
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown


console = Console()


def query_system(query: str, top_k: int = 5):
    """
    Query the RAG system.
    
    Args:
        query: User query
        top_k: Number of results to retrieve
    """
    # Initialize components
    embedder = PubMedEmbedder()
    vector_store = QdrantManager()
    retriever = MedicalRetriever(vector_store, embedder)
    generator = ResponseGenerator()
    
    # Retrieve documents
    console.print(f"\n[bold cyan]Searching for:[/bold cyan] {query}\n")
    retrieved_docs = retriever.retrieve(query, top_k=top_k)
    
    # Generate response
    response = generator.generate_response(query, retrieved_docs)
    
    # Display results
    console.print(Panel(
        response['answer'],
        title="[bold green]Answer[/bold green]",
        border_style="green"
    ))
    
    console.print(f"\n[bold]Confidence:[/bold] {response['confidence']:.2%}")
    console.print(f"[bold]Sources used:[/bold] {response['num_sources']}\n")
    
    # Display sources
    if response['sources']:
        console.print("[bold cyan]Sources:[/bold cyan]")
        for i, source in enumerate(response['sources'], 1):
            console.print(f"\n{i}. [bold]{source.get('title', 'Unknown')}[/bold]")
            console.print(f"   Section: {source.get('section', 'N/A')}")
            console.print(f"   Relevance: {source.get('score', 0):.3f}")
    
    # Display retrieved chunks
    console.print("\n[bold cyan]Retrieved Text Chunks:[/bold cyan]")
    for i, doc in enumerate(retrieved_docs[:3], 1):
        text = doc['text'][:300] + "..." if len(doc['text']) > 300 else doc['text']
        console.print(f"\n[dim]{i}. Score: {doc.get('score', 0):.3f}[/dim]")
        console.print(f"{text}\n")


def interactive_mode():
    """Run in interactive mode."""
    console.print(Panel(
        "[bold green]Medical Research Assistant - Phase 1[/bold green]\n"
        "Enter your queries or 'quit' to exit",
        border_style="blue"
    ))
    
    while True:
        try:
            query = console.input("\n[bold yellow]Query:[/bold yellow] ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                console.print("[green]Goodbye![/green]")
                break
            
            if not query:
                continue
            
            query_system(query)
            
        except KeyboardInterrupt:
            console.print("\n[green]Goodbye![/green]")
            break
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            log.error(f"Query failed: {e}", exc_info=True)


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Query the medical RAG system")
    parser.add_argument("query", nargs="*", help="Query text (optional for interactive mode)")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    
    args = parser.parse_args()
    
    try:
        if args.interactive or not args.query:
            interactive_mode()
        else:
            query = " ".join(args.query)
            query_system(query, args.top_k)
    
    except Exception as e:
        log.error(f"System error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()