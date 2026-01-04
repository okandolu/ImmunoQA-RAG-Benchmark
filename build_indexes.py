"""Build and save persistent vector indexes for all chunking strategies."""
import os
import argparse
from pathlib import Path

from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

import config
from chunking import load_documents, get_chunking_strategy
from vector_store import VectorStoreManager
from openrouter_embeddings import OpenRouterEmbedding
from deepseek_llm import DeepSeekLLM


def setup_models():
    """Initialize embedding and LLM models."""
    print("Initializing models...")

    # Set OpenAI API key (for LLM)
    os.environ["OPENAI_API_KEY"] = config.OPENAI_API_KEY

    # Initialize embedding model based on type
    if config.EMBEDDING_TYPE == "openrouter":
        print(f"Using OpenRouter embeddings: {config.EMBEDDING_MODEL}")
        print(f"  - Model: {config.EMBEDDING_MODEL}")
        print(f"  - Context length: 32,768 tokens")
        print(f"  - Cost: $0.01 per million tokens")
        embed_model = OpenRouterEmbedding(
            model=config.EMBEDDING_MODEL,
            api_key=config.OPENROUTER_API_KEY,
            api_base=config.OPENROUTER_BASE_URL
        )
    elif config.EMBEDDING_TYPE == "openai":
        print(f"Using OpenAI embeddings: {config.EMBEDDING_MODEL}")
        embed_model = OpenAIEmbedding(
            model=config.EMBEDDING_MODEL,
            api_key=config.OPENAI_API_KEY
        )
    else:
        print(f"Using HuggingFace embeddings: {config.EMBEDDING_MODEL}")
        embed_model = HuggingFaceEmbedding(
            model_name=config.EMBEDDING_MODEL,
            device="cuda"  # Using GPU for faster processing
        )

    # Initialize LLM based on type
    if config.LLM_TYPE == "deepseek":
        print(f"Using DeepSeek LLM: {config.LLM_MODEL}")
        print(f"  - Model: {config.LLM_MODEL}")
        print(f"  - Context: 128K tokens")
        print(f"  - Cost: $0.28/M input, $0.42/M output")
        llm = DeepSeekLLM(
            model=config.LLM_MODEL,
            temperature=config.TEMPERATURE,
            api_key=config.DEEPSEEK_API_KEY,
            api_base=config.DEEPSEEK_BASE_URL
        )
    elif config.LLM_TYPE == "openrouter":
        print(f"Using OpenRouter LLM: {config.LLM_MODEL}")
        llm = OpenAI(
            model=config.LLM_MODEL,
            temperature=config.TEMPERATURE,
            api_key=config.OPENROUTER_API_KEY,
            base_url=config.OPENROUTER_BASE_URL
        )
    else:
        print(f"Using OpenAI LLM: {config.LLM_MODEL}")
        llm = OpenAI(
            model=config.LLM_MODEL,
            temperature=config.TEMPERATURE,
            api_key=config.OPENAI_API_KEY
        )

    # Set global settings
    Settings.embed_model = embed_model
    Settings.llm = llm

    return embed_model, llm


def build_all_indexes(force_rebuild: bool = False, strategies: list = None):
    """
    Build and save vector indexes for all (or specified) chunking strategies.

    Args:
        force_rebuild: If True, rebuild indexes even if they already exist
        strategies: List of strategy names to build. If None, builds all.
    """
    print("=" * 60)
    print("Building Vector Store Indexes")
    print("=" * 60)

    # Setup
    embed_model, _ = setup_models()
    manager = VectorStoreManager(base_dir=config.VECTOR_STORE_DIR)

    # Load documents once
    print("\nLoading documents...")
    documents = load_documents(config.BOOKS_FOLDER)

    # Default strategies if none specified
    if strategies is None:
        strategies = ['naive', 'semantic', 'paragraph', 'context_enriched', 'structure_aware']

    print(f"\nWill build indexes for strategies: {', '.join(strategies)}")

    # Build index for each strategy
    for strategy in strategies:
        print(f"\n{'=' * 60}")
        print(f"Processing: {strategy.upper()} chunking strategy")
        print(f"{'=' * 60}")

        try:
            # Check if already exists
            if manager.store_exists(strategy) and not force_rebuild:
                print(f"✓ Vector store for '{strategy}' already exists.")
                info = manager.get_store_info(strategy)
                print(f"  Path: {info['path']}")
                print(f"  Size: {info['size_mb']:.2f} MB")
                if 'num_documents' in info:
                    print(f"  Documents: {info['num_documents']}")
                print("  Use --force to rebuild.")
                continue

            # Create chunks
            print(f"\nCreating chunks using {strategy} strategy...")
            # Get LLM from Settings for strategies that need it
            llm = Settings.llm if hasattr(Settings, 'llm') else None
            nodes = get_chunking_strategy(strategy, documents, embed_model, llm)

            # Build and save index
            manager.build_and_save_index(
                nodes=nodes,
                strategy_name=strategy,
                embed_model=embed_model,
                force_rebuild=force_rebuild
            )

            # Show info
            info = manager.get_store_info(strategy)
            print(f"\n✓ Successfully built and saved '{strategy}' index")
            print(f"  Path: {info['path']}")
            print(f"  Size: {info['size_mb']:.2f} MB")

        except Exception as e:
            print(f"\n✗ Error building '{strategy}' index: {e}")
            import traceback
            traceback.print_exc()
            continue

    print("\n" + "=" * 60)
    print("Build process complete!")
    print("=" * 60)

    # List all available stores
    available = manager.list_available_stores()
    if available:
        print("\nAvailable vector stores:")
        for store in available:
            info = manager.get_store_info(store)
            print(f"  • {store}: {info['size_mb']:.2f} MB")
    else:
        print("\nNo vector stores available.")


def list_indexes():
    """List all available vector indexes."""
    manager = VectorStoreManager(base_dir=config.VECTOR_STORE_DIR)
    available = manager.list_available_stores()

    print("=" * 60)
    print("Available Vector Stores")
    print("=" * 60)

    if not available:
        print("\nNo vector stores found.")
        print(f"Run 'python build_indexes.py' to build them.")
        return

    print()
    for store in available:
        info = manager.get_store_info(store)
        print(f"Strategy: {store}")
        print(f"  Path: {info['path']}")
        print(f"  Size: {info['size_mb']:.2f} MB")
        if 'num_documents' in info:
            print(f"  Documents: {info['num_documents']}")
        print()


def delete_index(strategy_name: str):
    """Delete a specific vector index."""
    manager = VectorStoreManager(base_dir=config.VECTOR_STORE_DIR)

    print(f"Deleting vector store for '{strategy_name}'...")
    if manager.delete_index(strategy_name):
        print(f"✓ Successfully deleted '{strategy_name}' vector store")
    else:
        print(f"✗ Vector store '{strategy_name}' not found")


def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Build and manage persistent vector store indexes for RAG evaluation"
    )

    parser.add_argument(
        '--force',
        action='store_true',
        help='Force rebuild indexes even if they already exist'
    )

    parser.add_argument(
        '--strategies',
        nargs='+',
        choices=[
            'naive',
            'semantic',
            'paragraph',
            'context_enriched',
            'structure_aware',
            'agentic',
        ],
        help='Specific strategies to build (default: all)'
    )

    parser.add_argument(
        '--list',
        action='store_true',
        help='List all available vector stores'
    )

    parser.add_argument(
        '--delete',
        type=str,
        metavar='STRATEGY',
        help='Delete a specific vector store'
    )

    args = parser.parse_args()

    if args.list:
        list_indexes()
    elif args.delete:
        delete_index(args.delete)
    else:
        build_all_indexes(
            force_rebuild=args.force,
            strategies=args.strategies
        )


if __name__ == "__main__":
    main()
