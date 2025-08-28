#!/usr/bin/env python3
"""
Simple startup script for the RAG system.

This script provides an easy way to start the RAG system with proper validation
and helpful error messages.
"""

import os
import sys
from pathlib import Path

def check_requirements():
    """Check if all requirements are met."""
    print("🔍 Checking requirements...")
    
    # Check if .env file exists
    if not os.path.exists('.env'):
        print("❌ .env file not found!")
        print("💡 Please copy .env.example to .env and add your OpenAI API key")
        print("   cp .env.example .env")
        return False
    
    # Check if OpenAI API key is set
    from dotenv import load_dotenv
    load_dotenv()
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key or api_key == 'your_openai_api_key_here':
        print("❌ OpenAI API key not configured!")
        print("💡 Please set your OPENAI_API_KEY in the .env file")
        return False
    
    # Check if required packages are installed
    try:
        import openai
        import chromadb
        import fastapi
        import uvicorn
        print("✅ All requirements satisfied")
        return True
    except ImportError as e:
        print(f"❌ Missing required package: {e}")
        print("💡 Please install requirements: pip install -r requirements.txt")
        return False

def start_server():
    """Start the RAG system server."""
    print("\n🚀 Starting Simple RAG System...")
    print("=" * 50)
    
    if not check_requirements():
        sys.exit(1)
    
    # Test the system first
    print("\n🧪 Testing system initialization...")
    try:
        from rag_system import SimpleRAGSystem
        rag = SimpleRAGSystem()
        status = rag.get_system_status()
        
        if status['success'] and status['status']['openai_api_key_valid']:
            print("✅ System test passed!")
        else:
            print("❌ System test failed - Invalid OpenAI API key")
            sys.exit(1)
    except Exception as e:
        print(f"❌ System test failed: {e}")
        sys.exit(1)
    
    # Start the server
    print("\n🌐 Starting API server...")
    print("📍 Server will be available at: http://localhost:8000")
    print("📖 API documentation: http://localhost:8000/docs")
    print("\n💡 Press Ctrl+C to stop the server")
    print("=" * 50)
    
    try:
        import uvicorn
        from config import config
        
        uvicorn.run(
            "api_server:app",
            host=config.API_HOST,
            port=config.API_PORT,
            reload=True,
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped. Goodbye!")
    except Exception as e:
        print(f"\n❌ Server error: {e}")
        sys.exit(1)

def main():
    """Main function."""
    print("🤖 Simple RAG System Launcher")
    print("=" * 50)
    
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == 'example':
            print("🎯 Running example usage...")
            try:
                import subprocess
                subprocess.run([sys.executable, 'example_usage.py'])
            except Exception as e:
                print(f"❌ Error running example: {e}")
        
        elif command == 'test':
            print("🧪 Running system test...")
            if check_requirements():
                try:
                    from rag_system import SimpleRAGSystem
                    rag = SimpleRAGSystem()
                    status = rag.get_system_status()
                    print(f"✅ System status: {status}")
                except Exception as e:
                    print(f"❌ Test failed: {e}")
        
        elif command == 'reset':
            print("🗑️  Resetting system...")
            try:
                from rag_system import SimpleRAGSystem
                rag = SimpleRAGSystem()
                result = rag.reset_system()
                if result['success']:
                    print("✅ System reset successfully")
                else:
                    print(f"❌ Reset failed: {result['message']}")
            except Exception as e:
                print(f"❌ Reset error: {e}")
        
        elif command == 'help':
            print_help()
        
        else:
            print(f"❌ Unknown command: {command}")
            print_help()
    
    else:
        start_server()

def print_help():
    """Print help information."""
    print("""
🆘 Usage: python start_server.py [command]

Commands:
  (no command)  Start the API server (default)
  example       Run the example usage script
  test          Test system configuration
  reset         Reset the entire system (delete all data)
  help          Show this help message

Examples:
  python start_server.py          # Start the server
  python start_server.py example  # Run example
  python start_server.py test     # Test configuration
  python start_server.py reset    # Reset system

📖 For more information, see README.md
""")

if __name__ == "__main__":
    main()