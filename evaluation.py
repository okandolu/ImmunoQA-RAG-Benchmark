"""Main evaluation pipeline for comparing RAG approaches."""
import os
import re
import json
from pathlib import Path
from typing import List, Dict
from datetime import datetime

import pandas as pd
from tqdm import tqdm
from sqlalchemy import create_engine, text

from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

import config
from chunking import load_documents, get_chunking_strategy
from vector_store import VectorStoreManager
from openrouter_embeddings import OpenRouterEmbedding
from deepseek_llm import DeepSeekLLM


def format_multiple_choice_question(row: pd.Series) -> str:
    """Format a multiple choice question with options."""
    question = f"{row['question_text']}\n\n"
    question += f"A. {row['option_a']}\n"
    question += f"B. {row['option_b']}\n"
    question += f"C. {row['option_c']}\n"
    question += f"D. {row['option_d']}\n"
    return question


def extract_answer_letter(response_text: str) -> str:
    """
    Extract the answer letter (A, B, C, or D) from LLM response.
    Tries multiple patterns to find the answer.
    """
    # Clean the response
    response_text = response_text.strip().upper()

    # Pattern 1: Look for explicit "Answer: X" or "The answer is X"
    match = re.search(r'(?:ANSWER|CORRECT)\s*(?:IS|:)?\s*([A-D])', response_text)
    if match:
        return match.group(1)

    # Pattern 2: Look for standalone letter at start
    match = re.match(r'^\s*([A-D])[\.\,\s]', response_text)
    if match:
        return match.group(1)

    # Pattern 3: Look for "X." or "X)" at the start
    match = re.match(r'^\s*([A-D])[\.\)]', response_text)
    if match:
        return match.group(1)

    # Pattern 4: Find first occurrence of A, B, C, or D
    match = re.search(r'\b([A-D])\b', response_text)
    if match:
        return match.group(1)

    # If no letter found, return the whole response (will be marked as wrong)
    return response_text[:10]


def load_questions_from_db() -> pd.DataFrame:
    """Load questions and answers from the database."""
    print(f"Connecting to database: {config.DATABASE_URL}")
    engine = create_engine(config.DATABASE_URL)

    # Load multiple choice questions with options A-D, including filename
    query = """
    SELECT id, question_text, option_a, option_b, option_c, option_d,
           correct_answer, has_image, chapter_number, chapter_title, filename
    FROM questions
    """

    try:
        df = pd.read_sql(query, engine)
        print(f"Loaded {len(df)} questions from database")

        # Show PDF file breakdown
        if 'filename' in df.columns:
            pdf_counts = df['filename'].value_counts()
            print(f"Questions from {len(pdf_counts)} PDF file(s):")
            for pdf_name, count in pdf_counts.items():
                print(f"  - {pdf_name}: {count} questions")

        # Filter out questions with images if configured
        if config.EXCLUDE_IMAGE_QUESTIONS:
            initial_count = len(df)
            df = df[df['has_image'] == 0]
            print(f"Filtered out {initial_count - len(df)} questions with images")
            print(f"{len(df)} questions remaining")

        return df
    except Exception as e:
        print(f"Error loading questions: {e}")
        print("Make sure your database table exists with the correct schema")
        raise


def setup_llm_and_embeddings():
    """Initialize LLM and embedding models."""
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

    return llm, embed_model


def evaluate_no_rag(questions_df: pd.DataFrame, llm: OpenAI) -> List[Dict]:
    """Evaluate questions without RAG (pure LLM)."""
    print("\n=== Evaluating WITHOUT RAG ===")
    results = []

    for _, row in tqdm(questions_df.iterrows(), total=len(questions_df)):
        # Format the multiple choice question
        question = format_multiple_choice_question(row)
        correct_answer = row['correct_answer']

        # Ask LLM directly without context
        prompt = (
            f"Answer the following medical multiple choice question. "
            f"Respond with only the letter (A, B, C, or D) of the correct answer.\n\n"
            f"{question}"
        )
        response = llm.complete(prompt)

        # Extract answer letter from response
        extracted_answer = extract_answer_letter(response.text)

        results.append({
            'question_id': row['id'],
            'filename': row['filename'],
            'chapter_number': row['chapter_number'],
            'chapter_title': row['chapter_title'],
            'question': row['question_text'],
            'correct_answer': correct_answer,
            'generated_answer_raw': response.text,
            'generated_answer': extracted_answer,
            'method': 'no_rag',
            'prompt': prompt
        })

    return results


def evaluate_with_rag(questions_df: pd.DataFrame, index: VectorStoreIndex, strategy_name: str) -> List[Dict]:
    """Evaluate questions with RAG using the given index."""
    print(f"\n=== Evaluating WITH RAG ({strategy_name} chunking) ===")
    # Check if evidence filtering is enabled
    if config.ENABLE_EVIDENCE_FILTERING:
        print(f"✓ Evidence filtering ENABLED")
        print(f"  - Method: {config.EVIDENCE_FILTER_METHOD}")
        print(f"  - Threshold: {config.EVIDENCE_FILTER_THRESHOLD}")
        print(f"  - Max nodes: {config.EVIDENCE_FILTER_MAX_NODES}")
        print(f"  - Adaptive: {config.EVIDENCE_FILTER_ADAPTIVE}")

    results = []

    # Create query engine with custom prompt
    from llama_index.core.prompts import PromptTemplate

    qa_prompt_template = (
        "Context information is below.\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "Given the context information above, answer the following medical multiple choice question.\n"
        "Respond with only the letter (A, B, C, or D) of the correct answer.\n\n"
        "Question: {query_str}\n"
        "Answer: "
    )

    qa_prompt = PromptTemplate(qa_prompt_template)

    # Create query engine with or without filtering
    if config.ENABLE_EVIDENCE_FILTERING:
        from filtered_retriever import create_filtered_query_engine
        query_engine = create_filtered_query_engine(
            index=index,
            similarity_top_k=config.TOP_K_RETRIEVAL,
            filter_method=config.EVIDENCE_FILTER_METHOD,
            filter_threshold=config.EVIDENCE_FILTER_THRESHOLD,
            max_nodes=config.EVIDENCE_FILTER_MAX_NODES,
            adaptive=config.EVIDENCE_FILTER_ADAPTIVE,
            verbose=False,  # Set to True for debugging
            text_qa_template=qa_prompt
        )
    else:
        query_engine = index.as_query_engine(
            similarity_top_k=config.TOP_K_RETRIEVAL,
            text_qa_template=qa_prompt
        )

    for _, row in tqdm(questions_df.iterrows(), total=len(questions_df)):
        # Format the multiple choice question
        question = format_multiple_choice_question(row)
        correct_answer = row['correct_answer']

        # Apply query reformulation if enabled
        reformulation_data = None
        query_to_use = question

        # Query with RAG (using reformulated query if enabled)
        response = query_engine.query(query_to_use)

        # Extract answer letter from response
        extracted_answer = extract_answer_letter(str(response))

        # Reconstruct the full prompt sent to the LLM
        context_str = ""
        if hasattr(response, 'source_nodes') and response.source_nodes:
            # Combine all retrieved context
            context_str = "\n\n".join([node.node.get_content() for node in response.source_nodes])

        # Fill in the prompt template with actual values
        full_prompt = qa_prompt_template.format(
            context_str=context_str,
            query_str=query_to_use
        )

        result_entry = {
            'question_id': row['id'],
            'filename': row['filename'],
            'chapter_number': row['chapter_number'],
            'chapter_title': row['chapter_title'],
            'question': row['question_text'],
            'correct_answer': correct_answer,
            'generated_answer_raw': str(response),
            'generated_answer': extracted_answer,
            'method': f'rag_{strategy_name}',
            'source_nodes': len(response.source_nodes) if hasattr(response, 'source_nodes') else 0,
            'prompt': full_prompt
        }

        # Add reformulation data if used
        if reformulation_data:
            result_entry['query_reformulated'] = reformulation_data['reformulated']
            result_entry['query_rationale'] = reformulation_data['rationale']
            result_entry['query_used'] = query_to_use
        else:
            result_entry['query_reformulated'] = None
            result_entry['query_rationale'] = None
            result_entry['query_used'] = question

        results.append(result_entry)

    return results


def calculate_accuracy(results: List[Dict]) -> Dict:
    """
    Calculate accuracy metrics for multiple choice questions.
    Compares extracted answer letter with correct answer letter.
    """
    print("\nCalculating accuracy...")

    correct = 0
    for result in results:
        # Simple letter match (case-insensitive)
        generated = result['generated_answer'].strip().upper()
        correct_ans = str(result['correct_answer']).strip().upper()

        if generated == correct_ans:
            correct += 1

    accuracy = correct / len(results) if results else 0

    return {
        'total_questions': len(results),
        'correct_answers': correct,
        'accuracy': accuracy
    }


def calculate_per_pdf_accuracy(results: List[Dict]) -> Dict[str, Dict]:
    """
    Calculate accuracy metrics grouped by PDF filename.
    Returns a dictionary mapping filename to accuracy metrics.
    """
    print("\nCalculating per-PDF accuracy...")

    # Group results by filename
    pdf_results = {}
    for result in results:
        filename = result.get('filename', 'unknown')
        if filename not in pdf_results:
            pdf_results[filename] = []
        pdf_results[filename].append(result)

    # Calculate accuracy for each PDF
    pdf_metrics = {}
    for filename, pdf_res in pdf_results.items():
        correct = 0
        for result in pdf_res:
            generated = result['generated_answer'].strip().upper()
            correct_ans = str(result['correct_answer']).strip().upper()
            if generated == correct_ans:
                correct += 1

        accuracy = correct / len(pdf_res) if pdf_res else 0
        pdf_metrics[filename] = {
            'total_questions': len(pdf_res),
            'correct_answers': correct,
            'accuracy': accuracy
        }

    return pdf_metrics


def save_results(all_results: List[Dict], metrics: Dict[str, Dict]):
    """Save results to files."""
    output_dir = Path(config.OUTPUT_FOLDER)
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save detailed results
    results_df = pd.DataFrame(all_results)
    results_file = output_dir / f"detailed_results_{timestamp}.csv"
    results_df.to_csv(results_file, index=False)
    print(f"\nDetailed results saved to: {results_file}")

    # Save metrics summary
    metrics_file = output_dir / f"metrics_summary_{timestamp}.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics summary saved to: {metrics_file}")

    # Calculate and save per-PDF metrics for each method
    per_pdf_metrics = {}
    methods = set(result['method'] for result in all_results)

    for method in methods:
        method_results = [r for r in all_results if r['method'] == method]
        per_pdf_metrics[method] = calculate_per_pdf_accuracy(method_results)

    # Save per-PDF metrics
    pdf_metrics_file = output_dir / f"per_pdf_metrics_{timestamp}.json"
    with open(pdf_metrics_file, 'w') as f:
        json.dump(per_pdf_metrics, f, indent=2)
    print(f"Per-PDF metrics saved to: {pdf_metrics_file}")

    # Create per-PDF summary CSV for easy viewing
    pdf_summary_data = []
    for method in sorted(methods):
        for pdf_name, pdf_metric in sorted(per_pdf_metrics[method].items()):
            pdf_summary_data.append({
                'method': method,
                'pdf_filename': pdf_name,
                'total_questions': pdf_metric['total_questions'],
                'correct_answers': pdf_metric['correct_answers'],
                'accuracy': pdf_metric['accuracy']
            })

    pdf_summary_df = pd.DataFrame(pdf_summary_data)
    pdf_summary_file = output_dir / f"per_pdf_summary_{timestamp}.csv"
    pdf_summary_df.to_csv(pdf_summary_file, index=False)
    print(f"Per-PDF summary saved to: {pdf_summary_file}")

    # Print overall summary
    print("\n=== OVERALL RESULTS SUMMARY ===")
    for method, metric in metrics.items():
        print(f"\n{method}:")
        print(f"  Accuracy: {metric['accuracy']:.2%}")
        print(f"  Correct: {metric['correct_answers']}/{metric['total_questions']}")

    # Print per-PDF summary
    print("\n=== PER-PDF RESULTS SUMMARY ===")
    for method in sorted(methods):
        print(f"\n{method}:")
        for pdf_name in sorted(per_pdf_metrics[method].keys()):
            pdf_metric = per_pdf_metrics[method][pdf_name]
            print(f"  {pdf_name}:")
            print(f"    Accuracy: {pdf_metric['accuracy']:.2%} "
                  f"({pdf_metric['correct_answers']}/{pdf_metric['total_questions']})")


def main(use_persistent_stores: bool = True, force_rebuild: bool = False):
    """
    Main evaluation pipeline.

    Args:
        use_persistent_stores: If True, use pre-built vector stores from disk.
                              If False, build indexes on-the-fly (old behavior).
        force_rebuild: If True and use_persistent_stores=True, rebuild indexes
                      even if they already exist.
    """
    print("=" * 60)
    print("RAG Medical Q&A Research Pipeline")
    print("=" * 60)

    # Setup
    llm, embed_model = setup_llm_and_embeddings()
    questions_df = load_questions_from_db()

    # Initialize vector store manager
    manager = VectorStoreManager(base_dir=config.VECTOR_STORE_DIR)

    all_results = []
    metrics = {}

    # 1. Evaluate without RAG
    no_rag_results = evaluate_no_rag(questions_df, llm)
    all_results.extend(no_rag_results)
    metrics['no_rag'] = calculate_accuracy(no_rag_results)

    # 2. Evaluate with different chunking strategies
    strategies = ['naive', 'paragraph', 'semantic', 'context_enriched', 'structure_aware']
    for strategy in strategies:
        print(f"\n{'=' * 60}")
        print(f"Processing {strategy.upper()} chunking strategy")
        print(f"{'=' * 60}")

        try:
            if use_persistent_stores:
                # Try to load pre-built index
                if manager.store_exists(strategy) and not force_rebuild:
                    print(f"Loading pre-built vector store for '{strategy}'...")
                    index = manager.load_index(strategy, embed_model)
                else:
                    # Build and save if doesn't exist or force_rebuild
                    print(f"Building new vector store for '{strategy}'...")
                    documents = load_documents(config.BOOKS_FOLDER)
                    nodes = get_chunking_strategy(strategy, documents, embed_model, llm)
                    index = manager.build_and_save_index(
                        nodes=nodes,
                        strategy_name=strategy,
                        embed_model=embed_model,
                        force_rebuild=force_rebuild
                    )
            else:
                # Old behavior: build on-the-fly without saving
                print(f"Building temporary vector index for '{strategy}'...")
                documents = load_documents(config.BOOKS_FOLDER)
                nodes = get_chunking_strategy(strategy, documents, embed_model, llm)
                index = VectorStoreIndex(nodes, embed_model=embed_model)

            # Evaluate
            rag_results = evaluate_with_rag(questions_df, index, strategy)
            all_results.extend(rag_results)
            metrics[f'rag_{strategy}'] = calculate_accuracy(rag_results)

        except Exception as e:
            print(f"\n✗ Error processing '{strategy}' strategy: {e}")
            print(f"Skipping '{strategy}' and continuing with other strategies...")
            import traceback
            traceback.print_exc()
            continue

    # Save all results
    save_results(all_results, metrics)

    print("\n" + "=" * 60)
    print("Evaluation complete!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate RAG approaches for medical Q&A"
    )
    parser.add_argument(
        '--no-persistent',
        action='store_true',
        help='Build indexes on-the-fly instead of using persistent stores'
    )
    parser.add_argument(
        '--force-rebuild',
        action='store_true',
        help='Force rebuild vector stores even if they exist'
    )

    args = parser.parse_args()

    main(
        use_persistent_stores=not args.no_persistent,
        force_rebuild=args.force_rebuild
    )
