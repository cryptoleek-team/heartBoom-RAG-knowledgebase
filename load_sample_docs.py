#!/usr/bin/env python3
"""
Script to load all documents from sample_data folder into the RAG system.

This script will:
1. Initialize the RAG system
2. Find all supported documents in sample_data folder
3. Add them to the vector database
4. Show the results
"""

import os
from pathlib import Path
from rag_system import SimpleRAGSystem

def load_sample_documents():
    """Load all documents from sample_data folder into RAG system."""
    print("🚀 Loading Sample Documents into RAG System")
    print("=" * 50)
    
    # Initialize the RAG system
    print("\n1. Initializing RAG system...")
    try:
        rag = SimpleRAGSystem()
        print("✅ RAG system initialized successfully!")
    except Exception as e:
        print(f"❌ Failed to initialize RAG system: {e}")
        print("\n💡 Make sure you have:")
        print("   - Created a .env file with your OPENAI_API_KEY")
        print("   - Installed all dependencies: pip install -r requirements.txt")
        return
    
    # Find all files in sample_data directory
    sample_data_dir = Path("sample_data")
    if not sample_data_dir.exists():
        print(f"❌ Sample data directory not found: {sample_data_dir}")
        return
    
    print(f"\n2. Scanning {sample_data_dir} for documents...")
    
    # Get all files in sample_data
    all_files = []
    for file_path in sample_data_dir.iterdir():
        if file_path.is_file():
            all_files.append(str(file_path))
    
    if not all_files:
        print("❌ No files found in sample_data directory")
        return
    
    print(f"📁 Found {len(all_files)} files:")
    for file_path in all_files:
        print(f"   - {Path(file_path).name}")
    
    # Add documents to the system
    print("\n3. Adding documents to RAG system...")
    total_chunks = 0
    successful_docs = 0
    failed_docs = []
    
    for file_path in all_files:
        print(f"\n📄 Processing {Path(file_path).name}...")
        result = rag.add_document(file_path)
        
        if result["success"]:
            chunks_added = result['chunks_added']
            total_chunks += chunks_added
            successful_docs += 1
            print(f"   ✅ Added {chunks_added} chunks")
        else:
            failed_docs.append((Path(file_path).name, result['message']))
            print(f"   ❌ Failed: {result['message']}")
    
    # Show summary
    print("\n" + "=" * 50)
    print("📊 SUMMARY")
    print("=" * 50)
    print(f"✅ Successfully processed: {successful_docs} documents")
    print(f"📄 Total chunks added: {total_chunks}")
    
    if failed_docs:
        print(f"❌ Failed documents: {len(failed_docs)}")
        for filename, error in failed_docs:
            print(f"   - {filename}: {error}")
    
    # List current documents in system
    print("\n4. Current documents in RAG system:")
    docs_result = rag.list_documents()
    if docs_result["success"]:
        print(f"📚 Total documents: {docs_result['total_documents']}")
        print(f"📄 Total chunks: {docs_result['total_chunks']}")
        print("\n📋 Documents:")
        for doc in docs_result["documents"]:
            print(f"   - {doc['filename']}")
    else:
        print(f"❌ Failed to list documents: {docs_result.get('error', 'Unknown error')}")
    
    print("\n🎉 Document loading complete!")
    print("💡 You can now query these documents through the web interface or API")

if __name__ == "__main__":
    load_sample_documents()