
import os
import sys
import shutil
from pathlib import Path

# LangChain Imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ============================================
# CONFIGURATION
# ============================================
PDF_PATH = "Commercial_Module_Guide.pdf"
CHROMA_PATH = "./chroma_db"

# Check for local model first
LOCAL_MODEL_PATH = "./models/multilingual-e5-base"
if os.path.exists(LOCAL_MODEL_PATH):
    EMBEDDING_MODEL = LOCAL_MODEL_PATH
else:
    EMBEDDING_MODEL = "intfloat/multilingual-e5-base"

# Chunking parameters
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def print_banner():
    """Print startup banner."""
    print("\n" + "=" * 60)
    print("🏢 MEHR PLUS - Document Ingestion Tool")
    print("=" * 60 + "\n")


def check_pdf_exists():
    """Verify the PDF file exists."""
    if not os.path.exists(PDF_PATH):
        print(f"❌ ERROR: PDF file not found!")
        print(f"   Expected location: {os.path.abspath(PDF_PATH)}")
        print(f"\n📌 Please place '{PDF_PATH}' in the same directory as this script.")
        sys.exit(1)
    print(f"✅ Found PDF: {PDF_PATH}")
    print(f"   Size: {os.path.getsize(PDF_PATH) / 1024:.2f} KB\n")


def load_pdf():
    """Load PDF and extract pages."""
    print("📄 Loading PDF document...")
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    print(f"   ✓ Loaded {len(documents)} pages\n")
    return documents


def split_documents(documents):
    """Split documents into smaller chunks."""
    print(f"✂️  Splitting text into chunks...")
    print(f"   • Chunk size: {CHUNK_SIZE} characters")
    print(f"   • Overlap: {CHUNK_OVERLAP} characters")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ".", "!", "?", "،", "؛", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"   ✓ Created {len(chunks)} chunks\n")
    
    # Show sample chunk
    if chunks:
        print("📝 Sample chunk preview:")
        print("-" * 40)
        sample = chunks[0].page_content[:300].replace("\n", " ")
        print(f"   \"{sample}...\"")
        print("-" * 40 + "\n")
    
    return chunks


def create_embeddings():
    """Initialize the embedding model."""
    print(f"🧠 Loading embedding model...")
    print(f"   Model: {EMBEDDING_MODEL}")
    print("   ⏳ This may take a moment on first run...\n")
    
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    print("   ✓ Embedding model loaded!\n")
    return embeddings


def create_vector_store(chunks, embeddings, append_mode=False):
    """Create and persist the vector store."""
    # Clear existing database ONLY if not in append mode
    if not append_mode and os.path.exists(CHROMA_PATH):
        print(f"🗑️  Removing existing database at: {CHROMA_PATH}")
        shutil.rmtree(CHROMA_PATH)
    elif append_mode:
         print(f"➕ Appending to existing database at: {CHROMA_PATH}")
    
    print(f"💾 Updating vector database...")
    print(f"   Location: {os.path.abspath(CHROMA_PATH)}")
    print("   ⏳ Embedding chunks (this may take a few minutes)...\n")
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
        collection_metadata={"hnsw:space": "cosine"}
    )
    
    # Get collection stats
    collection_count = vectorstore._collection.count()
    
    print(f"   ✓ Vector database updated!")
    print(f"   ✓ Total vectors stored: {collection_count}\n")
    
    return vectorstore


def test_search(vectorstore):
    """Run a test search to verify the database."""
    print("🔍 Running test search...")
    test_query = "فاکتور فروش"
    
    results = vectorstore.similarity_search(test_query, k=2)
    
    if results:
        print(f"   ✓ Test query '{test_query}' returned {len(results)} results")
        print("   ✓ Database is working correctly!\n")
    else:
        print("   ⚠️ Warning: Test search returned no results\n")


def main(log_callback=None, target_file=None):
    """Main execution function."""
    def log(msg, level="INFO"):
        if log_callback:
            log_callback(msg, level)
        else:
            print(msg)

    log("🏢 MEHR PLUS - Document Ingestion Tool started")
    
    # Step 1: Find PDFs
    docs_dir = "./docs"
    if not os.path.exists(docs_dir):
        os.makedirs(docs_dir)
        log(f"📁 Created directory: {docs_dir}")

    # Determine files to process
    if target_file:
        target_path = os.path.join(docs_dir, target_file)
        if os.path.exists(target_path):
            pdf_files = [target_path]
            log(f"🎯 Targeted processing for: {target_file}")
            append_mode = True
        else:
            log(f"❌ Target file not found: {target_file}", "ERROR")
            return
    else:
        # Bulk process
        pdf_files = [os.path.join(docs_dir, f) for f in os.listdir(docs_dir) if f.lower().endswith(".pdf")]
        append_mode = False
    
    if not pdf_files:
        log("⚠️ No PDF files found to process.", "WARN")
        return
    
    if not target_file:
        log(f"✅ Found {len(pdf_files)} PDF(s) in {docs_dir}")
    
    # Step 2: Load and Merge Documents
    all_documents = []
    for pdf_path in pdf_files:
        log(f"📄 Loading {os.path.basename(pdf_path)}...")
        try:
            loader = PyPDFLoader(pdf_path)
            all_documents.extend(loader.load())
        except Exception as e:
            log(f"❌ Error loading {pdf_path}: {e}", "ERROR")
    
    log(f"   ✓ Total pages loaded: {len(all_documents)}")
    
    if not all_documents:
        log("❌ No content extracted from PDFs.", "ERROR")
        return

    # Step 3: Split into chunks
    log(f"✂️  Splitting text into chunks (Size: {CHUNK_SIZE})...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ".", "!", "?", "،", "؛", " ", ""]
    )
    chunks = text_splitter.split_documents(all_documents)
    log(f"   ✓ Created {len(chunks)} chunks")
    
    # Step 4: Create embeddings
    log(f"🧠 Loading embedding model: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    # Step 5: Create vector store
    # If target_file is set, we append. If not, we overwrite (default bulk behavior)
    if not append_mode and os.path.exists(CHROMA_PATH):
        log(f"🗑️  Cleaning existing database for fresh ingestion...")
        try:
            shutil.rmtree(CHROMA_PATH)
        except Exception as e:
            log(f"⚠️ Could not delete old database: {e}. Switching to update mode.", "WARN")
    elif append_mode:
        log(f"➕ Appending {len(chunks)} chunks to existing database...")
    
    log(f"💾 Updating vector database at {CHROMA_PATH}...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
        collection_metadata={"hnsw:space": "cosine"}
    )
    
    collection_count = vectorstore._collection.count()
    log(f"✅ SUCCESS! Total vectors stored: {collection_count}", "SUCCESS")


if __name__ == "__main__":
    main()