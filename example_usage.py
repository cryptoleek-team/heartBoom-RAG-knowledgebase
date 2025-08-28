#!/usr/bin/env python3
"""
Example usage script for the Simple RAG System.

This script demonstrates how to use the RAG system programmatically:
1. Initialize the system
2. Add documents
3. Query the system
4. Search documents
5. Manage documents

Make sure to set up your .env file with your OpenAI API key before running.
"""

import os
from pathlib import Path
from rag_system import SimpleRAGSystem

def main():
    print("🚀 Simple RAG System Example")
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
    
    # Check system status
    print("\n2. Checking system status...")
    status = rag.get_system_status()
    if status["success"]:
        print("✅ System status check passed")
        print(f"   - OpenAI API Key: {'Valid' if status['status']['openai_api_key_valid'] else 'Invalid'}")
        print(f"   - Model: {status['status']['openai_model']}")
        print(f"   - Supported file types: {', '.join(status['status']['supported_file_types'])}")
    else:
        print(f"❌ System status check failed: {status.get('error', 'Unknown error')}")
        return
    
    # Create sample documents for demonstration
    print("\n3. Creating sample documents...")
    create_sample_documents()
    
    # Add documents to the system
    print("\n4. Adding documents to RAG system...")
    sample_files = [
        "sample_data/company_info.txt",
        "sample_data/product_guide.md",
        "sample_data/faq.txt"
    ]
    
    for file_path in sample_files:
        if os.path.exists(file_path):
            result = rag.add_document(file_path)
            if result["success"]:
                print(f"✅ Added {result['chunks_added']} chunks from {Path(file_path).name}")
            else:
                print(f"❌ Failed to add {Path(file_path).name}: {result['message']}")
        else:
            print(f"⚠️  Sample file not found: {file_path}")
    
    # List documents in the system
    print("\n5. Listing documents in the system...")
    docs_result = rag.list_documents()
    if docs_result["success"]:
        print(f"📚 Total documents: {docs_result['total_documents']}")
        print(f"📄 Total chunks: {docs_result['total_chunks']}")
        for doc in docs_result["documents"]:
            print(f"   - {doc['filename']}")
    
    # Example queries
    print("\n6. Running example queries...")
    example_questions = [
        "What is the company's main product?",
        "How can I contact customer support?",
        "What are the pricing options?",
        "Tell me about the company's history"
    ]
    
    for question in example_questions:
        print(f"\n❓ Question: {question}")
        result = rag.query(question, n_results=3)
        
        if result["success"]:
            print(f"🤖 Answer: {result['answer']}")
            if result["sources"]:
                print(f"📖 Sources: {', '.join([Path(s).name for s in result['sources']])[:100]}...")
            print(f"💰 Tokens used: {result['usage']['total_tokens']}")
        else:
            print(f"❌ Query failed: {result.get('error', 'Unknown error')}")
        
        print("-" * 50)
    
    # Search example
    print("\n7. Document search example...")
    search_result = rag.search_documents("pricing", n_results=3)
    if search_result["success"]:
        print(f"🔍 Found {search_result['total_results']} relevant chunks for 'pricing':")
        for i, result in enumerate(search_result["results"][:2], 1):
            print(f"   {i}. {result['filename']} (Score: {result['relevance_score']:.3f})")
            print(f"      {result['content'][:100]}...")
    
    print("\n8. Example completed! 🎉")
    print("\n💡 Next steps:")
    print("   - Start the API server: python api_server.py")
    print("   - Add your own documents using the upload endpoint")
    print("   - Integrate with your frontend application")
    print("   - Customize the system configuration in config.py")

def create_sample_documents():
    """Create sample documents for demonstration."""
    os.makedirs("sample_data", exist_ok=True)
    
    # Sample company info
    company_info = """
Acme Corporation - Company Information

About Us:
Acme Corporation is a leading technology company founded in 2010. We specialize in developing innovative software solutions for businesses worldwide. Our headquarters is located in San Francisco, California.

Our Mission:
To empower businesses with cutting-edge technology solutions that drive growth and efficiency.

Products:
- AcmeCloud: Our flagship cloud computing platform
- AcmeAnalytics: Advanced data analytics software
- AcmeSecurity: Comprehensive cybersecurity solutions

Contact Information:
Email: info@acmecorp.com
Phone: +1 (555) 123-4567
Address: 123 Tech Street, San Francisco, CA 94105

Customer Support:
For technical support, please email support@acmecorp.com or call our 24/7 helpline at +1 (555) 987-6543.
"""
    
    # Sample product guide
    product_guide = """
# AcmeCloud Product Guide

## Overview
AcmeCloud is our premier cloud computing platform designed for modern businesses.

## Features
- **Scalable Infrastructure**: Auto-scaling capabilities
- **High Availability**: 99.9% uptime guarantee
- **Security**: Enterprise-grade security features
- **Integration**: Easy integration with existing systems

## Pricing
### Starter Plan
- $29/month
- Up to 5 users
- 100GB storage
- Basic support

### Professional Plan
- $99/month
- Up to 25 users
- 1TB storage
- Priority support

### Enterprise Plan
- Custom pricing
- Unlimited users
- Unlimited storage
- Dedicated support manager

## Getting Started
1. Sign up for an account
2. Choose your plan
3. Configure your workspace
4. Invite team members
5. Start building!
"""
    
    # Sample FAQ
    faq = """
Frequently Asked Questions

Q: How do I reset my password?
A: You can reset your password by clicking the "Forgot Password" link on the login page and following the instructions sent to your email.

Q: What payment methods do you accept?
A: We accept all major credit cards (Visa, MasterCard, American Express) and PayPal.

Q: Is there a free trial available?
A: Yes, we offer a 14-day free trial for all new customers. No credit card required.

Q: How can I upgrade my plan?
A: You can upgrade your plan anytime from your account dashboard. Changes take effect immediately.

Q: Do you offer refunds?
A: We offer a 30-day money-back guarantee for all paid plans.

Q: How do I contact customer support?
A: You can reach our support team via email at support@acmecorp.com or through the live chat feature in your dashboard.

Q: Is my data secure?
A: Yes, we use industry-standard encryption and security measures to protect your data. We are SOC 2 Type II certified.
"""
    
    # Write sample files
    with open("sample_data/company_info.txt", "w") as f:
        f.write(company_info)
    
    with open("sample_data/product_guide.md", "w") as f:
        f.write(product_guide)
    
    with open("sample_data/faq.txt", "w") as f:
        f.write(faq)
    
    print("✅ Sample documents created in 'sample_data/' directory")

if __name__ == "__main__":
    main()