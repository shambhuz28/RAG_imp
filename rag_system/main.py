"""Interactive entry point for the modular RAG system."""

from __future__ import annotations

from rag_system import config
from rag_system.pipeline.rag_pipeline import RAGPipeline

EXIT_COMMANDS = {"exit", "quit", "q"}


def print_sources(sources: list[str]) -> None:
    """Print source document names used for the answer."""
    print("Sources:")
    if not sources:
        print("- None")
        return

    for source in sources:
        print(f"- {source}")


def interactive_loop(pipeline: RAGPipeline) -> None:
    """Run a continuous question-answer loop until the user exits."""
    print()
    print("Interactive RAG session started.")
    print("Ask a question about the ingested documents.")
    print("Type 'exit', 'quit', or 'q' to stop.")

    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            break

        if not question:
            print("Enter a question or type 'exit' to stop.")
            continue

        if question.lower() in EXIT_COMMANDS:
            print("Session ended.")
            break

        try:
            result = pipeline.query(question)
        except Exception as exc:
            print(f"\nError: {exc}")
            continue

        print("\nAnswer:")
        print(result["answer"])
        print()
        print_sources(result["sources"])


def main() -> None:
    """Ingest all configured PDFs, then start continuous RAG querying."""
    if not config.GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not set. Add it to your .env file first.")

    pipeline = RAGPipeline()

    print(f"Scanning PDFs from: {pipeline.pdf_folder_path}")
    ingest_result = pipeline.ingest()
    print(
        f"Ingestion complete. Indexed {ingest_result['documents_indexed']} documents "
        f"into {ingest_result['chunks_indexed']} chunks."
    )

    interactive_loop(pipeline)


if __name__ == "__main__":
    main()
