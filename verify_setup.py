"""Verify that the setup is correct before running evaluation."""
import os
from pathlib import Path
from sqlalchemy import create_engine, text

import config


def check_env_file():
    """Check if .env file exists and has required variables."""
    print("1. Checking .env file...")
    if not Path(".env").exists():
        print("   ❌ .env file not found")
        print("   → Copy .env.example to .env and fill in your API key")
        return False

    if not config.OPENAI_API_KEY:
        print("   ❌ OPENAI_API_KEY not set in .env")
        return False

    print("   ✓ .env file configured")
    return True


def check_books_folder():
    """Check if books folder exists and contains PDFs."""
    print("2. Checking books folder...")
    books_path = Path(config.BOOKS_FOLDER)

    if not books_path.exists():
        print(f"   ❌ Books folder not found: {config.BOOKS_FOLDER}")
        print("   → Create the folder and add your PDF files")
        return False

    pdf_files = list(books_path.glob("**/*.pdf"))
    if not pdf_files:
        print(f"   ❌ No PDF files found in {config.BOOKS_FOLDER}")
        print("   → Add PDF medical textbooks to this folder")
        return False

    print(f"   ✓ Found {len(pdf_files)} PDF file(s)")
    for pdf in pdf_files[:3]:  # Show first 3
        print(f"     - {pdf.name}")
    if len(pdf_files) > 3:
        print(f"     ... and {len(pdf_files) - 3} more")
    return True


def check_database():
    """Check if database is accessible and has questions."""
    print("3. Checking database...")
    try:
        engine = create_engine(config.DATABASE_URL)
        with engine.connect() as conn:
            # Check if questions table exists
            result = conn.execute(text(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='questions'"
            ))
            if not result.fetchone():
                print("   ❌ Table 'questions' not found")
                print("   → Run: python parser.py <pdf_directory>")
                return False

            # Check if there are questions
            result = conn.execute(text("SELECT COUNT(*) as count FROM questions"))
            count = result.fetchone()[0]

            if count == 0:
                print("   ❌ No questions in database")
                print("   → Run: python parser.py <pdf_directory>")
                return False

            # Check questions without images
            result = conn.execute(text("SELECT COUNT(*) as count FROM questions WHERE has_image = 0"))
            no_image_count = result.fetchone()[0]

            print(f"   ✓ Database connected with {count} question(s)")
            if config.EXCLUDE_IMAGE_QUESTIONS:
                print(f"   ℹ {no_image_count} questions without images (EXCLUDE_IMAGE_QUESTIONS=True)")
            return True

    except Exception as e:
        print(f"   ❌ Database error: {e}")
        print("   → Run: python parser.py <pdf_directory>")
        print("   → Check your DATABASE_URL in .env")
        return False


def check_dependencies():
    """Check if required Python packages are installed."""
    print("4. Checking dependencies...")
    required_packages = [
        "llama_index",
        "openai",
        "sqlalchemy",
        "pandas",
        "transformers",
        "sentence_transformers"
    ]

    missing = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)

    if missing:
        print(f"   ❌ Missing packages: {', '.join(missing)}")
        print("   → Run: pip install -r requirements.txt")
        return False

    print("   ✓ All dependencies installed")
    return True


def main():
    """Run all verification checks."""
    print("=" * 60)
    print("Setup Verification")
    print("=" * 60)
    print()

    checks = [
        check_env_file(),
        check_dependencies(),
        check_books_folder(),
        check_database(),
    ]

    print()
    print("=" * 60)

    if all(checks):
        print("✓ All checks passed! You're ready to run:")
        print("  python evaluation.py")
    else:
        print("❌ Some checks failed. Please fix the issues above.")

    print("=" * 60)


if __name__ == "__main__":
    main()
