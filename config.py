"""Configuration for the RAG medical Q&A research pipeline."""
import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Database configuration
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///questions.db")

# Paths
BOOKS_FOLDER = "./books"  # Folder containing PDF books to chunk
OUTPUT_FOLDER = "./results"  # Where to save results
VECTOR_STORE_DIR = "./vector_stores"  # Where to save persistent vector databases

# Question filtering
EXCLUDE_IMAGE_QUESTIONS = True  # Skip questions that have images (has_image=1)

# Model configuration
# Using Qwen3-Embedding-8B via OpenRouter (API-based, no GPU needed)
# Ranked #1 on MTEB multilingual leaderboard with 32K context length
EMBEDDING_MODEL = "qwen/qwen3-embedding-8b"  # Best embedding model via OpenRouter
EMBEDDING_TYPE = "openrouter"  # Options: "openai", "openrouter", or "huggingface"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# OpenRouter API Key (get from https://openrouter.ai/)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# Alternative embedding models:
# Via OpenRouter:
# "qwen/qwen3-embedding-8b"  # #1 on MTEB, 32K context, $0.01/M tokens
# "openai/text-embedding-3-large"  # OpenAI's best, $0.13/M tokens
# Local HuggingFace (if using huggingface):
# "Alibaba-NLP/gte-large-en-v1.5"  # 434M params, good performance
# "BAAI/bge-large-en-v1.5"  # 335M params, excellent performance
# "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"  # 110M params, medical domain

# LLM Model Configuration
LLM_MODEL = "deepseek-chat"  # DeepSeek V3.2 via native API (100x cheaper than GPT-4)
LLM_TYPE = "deepseek"  # Options: "openai", "openrouter", or "deepseek"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# DeepSeek API Key (get from https://platform.deepseek.com/)
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")

# Alternative LLM models:
# Via DeepSeek native API:
# "deepseek-chat"  # DeepSeek V3.2, $0.28/M input, $0.42/M output, 128K context
# "deepseek-reasoner"  # DeepSeek V3.2 with thinking, $0.28/M input, $0.42/M output
# Via OpenRouter:
# "deepseek/deepseek-v3.2"  # Latest, $0.26/M input, $0.39/M output, 163K context
# Via OpenAI:
# "gpt-4"  # OpenAI GPT-4, ~$30/M input (expensive!)
# "gpt-3.5-turbo"  # OpenAI GPT-3.5, ~$0.50/M input

# Chunking parameters
# Naive character-based chunking
NAIVE_CHAR_CHUNK_SIZE = 512
NAIVE_CHAR_CHUNK_OVERLAP = 50

SEMANTIC_BUFFER_SIZE = 3  # Number of sentences to group in semantic chunking

# Paragraph-based chunking parameters
PARAGRAPH_CHUNK_SIZE = 1024  # Larger chunks to preserve paragraph integrity
PARAGRAPH_CHUNK_OVERLAP = 100

# Structure-aware chunking parameters
STRUCTURE_AWARE_CHUNK_SIZE = 1200
STRUCTURE_AWARE_CHUNK_OVERLAP = 80

# Context-enriched chunking parameters
CONTEXT_ENRICHED_CHUNK_SIZE = 512
CONTEXT_ENRICHED_CHUNK_OVERLAP = 50
CONTEXT_ENRICHED_CONTEXT_METHOD = "llm"  # Options: "llm" or "keywords"
CONTEXT_ENRICHED_LLM_CHUNK_CHARS = 1200  # Larger excerpt for better LLM context
CONTEXT_ENRICHED_KEYWORDS = 8  # Keywords to extract when using "keywords" method

# Evaluation parameters
TOP_K_RETRIEVAL = 15  # Number of chunks to retrieve for RAG
TEMPERATURE = 0.0  # LLM temperature for consistent results

# Evidence Filtering (Relevance Filtering)
# Filter retrieved passages to remove irrelevant content before LLM generation
ENABLE_EVIDENCE_FILTERING = True  # Set to True to enable filtering
EVIDENCE_FILTER_METHOD = "llm"  # Options: "llm", "cross_encoder", "embedding_threshold"
EVIDENCE_FILTER_THRESHOLD = 0.7  # Relevance threshold (0.0 to 1.0) - passages below this are filtered out
EVIDENCE_FILTER_ADAPTIVE = True  # Use adaptive thresholding based on score distribution
EVIDENCE_FILTER_MAX_NODES = 3  # Maximum nodes to keep after filtering (None = no limit)
EVIDENCE_FILTER_REMOVE_NOISY = False #Drop chunks that look like chunking artifacts
EVIDENCE_FILTER_NOISE_SCORE_THRESHOLD = 3  # Higher = stricter removal of noisy chunks

# Note: When filtering is enabled, retrieval strategy changes:
# 1. Retrieve more candidates (TOP_K_RETRIEVAL is used as initial retrieval)
# 2. Filter candidates based on relevance
# 3. Keep top EVIDENCE_FILTER_MAX_NODES for LLM generation
# Recommended: Increase TOP_K_RETRIEVAL to 10-15 when filtering is enabled

