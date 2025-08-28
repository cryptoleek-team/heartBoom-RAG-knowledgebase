import os
from typing import List, Dict, Any, Optional
from pathlib import Path
from document_processor import DocumentProcessor
from vector_database import VectorDatabase
from openai_client import OpenAIClient
from config import config

class SimpleRAGSystem:
    """Main RAG system that orchestrates document processing, storage, and querying."""
    
    def __init__(self):
        # Validate configuration
        config.validate()
        
        # Initialize components
        self.document_processor = DocumentProcessor()
        self.vector_db = VectorDatabase()
        self.openai_client = OpenAIClient()
        
        # Ensure upload directory exists
        os.makedirs(config.UPLOAD_DIRECTORY, exist_ok=True)
    
    def add_document(self, file_path: str) -> Dict[str, Any]:
        """Add a document to the RAG system."""
        try:
            # Check if file exists and is supported
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")
            
            if not self.document_processor.is_supported_file(file_path):
                raise ValueError(f"Unsupported file type: {Path(file_path).suffix}")
            
            # Process document
            documents = self.document_processor.process_file(file_path)
            
            if not documents:
                raise ValueError("No content extracted from document")
            
            # Add to vector database
            doc_ids = self.vector_db.add_documents(documents)
            
            return {
                "success": True,
                "message": f"Successfully added {len(documents)} chunks from {Path(file_path).name}",
                "file_path": file_path,
                "chunks_added": len(documents),
                "document_ids": doc_ids
            }
        
        except Exception as e:
            return {
                "success": False,
                "message": f"Error adding document: {str(e)}",
                "file_path": file_path
            }
    
    def add_documents_batch(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """Add multiple documents to the RAG system."""
        results = []
        for file_path in file_paths:
            result = self.add_document(file_path)
            results.append(result)
        return results
    
    def query(self, 
              question: str, 
              n_results: int = 5,
              source_filter: Optional[str] = None,
              include_context: bool = True) -> Dict[str, Any]:
        """Query the RAG system with a question."""
        try:
            # Search for relevant documents
            where_clause = None
            if source_filter:
                where_clause = {"source": {"$regex": source_filter}}
            
            search_results = self.vector_db.search(
                query=question,
                n_results=n_results,
                where=where_clause
            )
            
            if not search_results:
                # No relevant documents found, use simple response
                response_data = self.openai_client.generate_simple_response(
                    query=question,
                    system_prompt="You are a helpful AI assistant. The user asked a question but no relevant documents were found in the knowledge base. Please provide a helpful response and mention that no specific documents were found to answer their question."
                )
                
                return {
                    "success": True,
                    "question": question,
                    "answer": response_data["response"],
                    "sources": [],
                    "context_documents": [],
                    "usage": response_data["usage"],
                    "model": response_data["model"]
                }
            
            # Generate response with context
            response_data = self.openai_client.generate_response(
                query=question,
                context_documents=search_results
            )
            
            # Prepare response
            result = {
                "success": True,
                "question": question,
                "answer": response_data["response"],
                "sources": list(set(response_data["context_sources"])),
                "usage": response_data["usage"],
                "model": response_data["model"]
            }
            
            if include_context:
                result["context_documents"] = [
                    {
                        "content": doc["content"],
                        "source": doc["metadata"]["source"],
                        "filename": doc["metadata"]["filename"],
                        "relevance_score": 1 - doc["distance"] if doc["distance"] else None
                    }
                    for doc in search_results
                ]
            
            return result
        
        except Exception as e:
            return {
                "success": False,
                "question": question,
                "error": str(e)
            }
    
    def query_stream(self, 
                    question: str, 
                    n_results: int = 5,
                    source_filter: Optional[str] = None,
                    include_context: bool = True):
        """Query the RAG system with streaming response."""
        try:
            # Search for relevant documents
            if source_filter:
                search_results = self.vector_db.search_with_filter(
                    query=question,
                    n_results=n_results,
                    source_filter=source_filter
                )
            else:
                search_results = self.vector_db.search(
                    query=question,
                    n_results=n_results
                )
            
            if not search_results:
                yield {
                    "success": False,
                    "question": question,
                    "error": "No relevant documents found"
                }
                return
            
            # Generate streaming response with context
            response_data = self.openai_client.generate_response(
                query=question,
                context_documents=search_results,
                stream=True
            )
            
            # Yield initial metadata
            initial_data = {
                "success": True,
                "question": question,
                "sources": list(set(response_data["context_sources"])),
                "model": response_data["model"],
                "type": "metadata"
            }
            
            if include_context:
                initial_data["context_documents"] = [
                    {
                        "content": doc["content"],
                        "source": doc["metadata"]["source"],
                        "filename": doc["metadata"]["filename"],
                        "relevance_score": 1 - doc["distance"] if doc["distance"] else None
                    }
                    for doc in search_results
                ]
            
            yield initial_data
            
            # Stream the response chunks
            for chunk in response_data["stream"]:
                if chunk.choices[0].delta.content is not None:
                    yield {
                        "type": "content",
                        "content": chunk.choices[0].delta.content
                    }
            
            # Yield completion signal
            yield {
                "type": "done"
            }
            
        except Exception as e:
            yield {
                "success": False,
                "question": question,
                "error": str(e),
                "type": "error"
            }
    
    def remove_document(self, file_path: str) -> Dict[str, Any]:
        """Remove a document from the RAG system."""
        try:
            success = self.vector_db.delete_by_source(file_path)
            
            if success:
                return {
                    "success": True,
                    "message": f"Successfully removed document: {Path(file_path).name}",
                    "file_path": file_path
                }
            else:
                return {
                    "success": False,
                    "message": f"Failed to remove document: {Path(file_path).name}",
                    "file_path": file_path
                }
        
        except Exception as e:
            return {
                "success": False,
                "message": f"Error removing document: {str(e)}",
                "file_path": file_path
            }
    
    def list_documents(self) -> Dict[str, Any]:
        """List all documents in the RAG system."""
        try:
            sources = self.vector_db.list_sources()
            collection_info = self.vector_db.get_collection_info()
            
            return {
                "success": True,
                "documents": [
                    {
                        "source": source,
                        "filename": Path(source).name
                    }
                    for source in sources
                ],
                "total_documents": len(sources),
                "total_chunks": collection_info["document_count"]
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get system status and configuration."""
        try:
            collection_info = self.vector_db.get_collection_info()
            api_key_valid = self.openai_client.validate_api_key()
            
            return {
                "success": True,
                "status": {
                    "openai_api_key_valid": api_key_valid,
                    "openai_model": config.OPENAI_MODEL,
                    "embedding_model": config.OPENAI_EMBEDDING_MODEL,
                    "vector_database": collection_info,
                    "supported_file_types": self.document_processor.get_supported_extensions(),
                    "chunk_size": config.CHUNK_SIZE,
                    "chunk_overlap": config.CHUNK_OVERLAP
                }
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def reset_system(self) -> Dict[str, Any]:
        """Reset the entire RAG system (delete all documents)."""
        try:
            success = self.vector_db.reset_database()
            
            if success:
                return {
                    "success": True,
                    "message": "Successfully reset RAG system"
                }
            else:
                return {
                    "success": False,
                    "message": "Failed to reset RAG system"
                }
        
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def search_documents(self, query: str, n_results: int = 10) -> Dict[str, Any]:
        """Search for documents without generating a response."""
        try:
            search_results = self.vector_db.search(
                query=query,
                n_results=n_results
            )
            
            return {
                "success": True,
                "query": query,
                "results": [
                    {
                        "content": doc["content"],
                        "source": doc["metadata"]["source"],
                        "filename": doc["metadata"]["filename"],
                        "chunk_index": doc["metadata"]["chunk_index"],
                        "relevance_score": 1 - doc["distance"] if doc["distance"] else None
                    }
                    for doc in search_results
                ],
                "total_results": len(search_results)
            }
        
        except Exception as e:
            return {
                "success": False,
                "query": query,
                "error": str(e)
            }