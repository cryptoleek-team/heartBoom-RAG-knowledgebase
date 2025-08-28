import os
import uuid
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from config import config

class VectorDatabase:
    """ChromaDB-based vector database for document storage and retrieval."""
    
    def __init__(self):
        # Ensure persist directory exists
        os.makedirs(config.CHROMA_PERSIST_DIRECTORY, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=config.CHROMA_PERSIST_DIRECTORY,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Set up OpenAI embedding function
        self.embedding_function = embedding_functions.OpenAIEmbeddingFunction(
            api_key=config.OPENAI_API_KEY,
            model_name=config.OPENAI_EMBEDDING_MODEL
        )
        
        # Get or create collection
        self.collection = self._get_or_create_collection()
    
    def _get_or_create_collection(self):
        """Get existing collection or create new one."""
        try:
            collection = self.client.get_collection(
                name=config.CHROMA_COLLECTION_NAME,
                embedding_function=self.embedding_function
            )
        except Exception:
            # Collection doesn't exist, create it
            collection = self.client.create_collection(
                name=config.CHROMA_COLLECTION_NAME,
                embedding_function=self.embedding_function,
                metadata={"hnsw:space": "cosine"}
            )
        
        return collection
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> List[str]:
        """Add documents to the vector database."""
        if not documents:
            return []
        
        # Prepare data for ChromaDB
        ids = []
        texts = []
        metadatas = []
        
        for doc in documents:
            doc_id = str(uuid.uuid4())
            ids.append(doc_id)
            texts.append(doc['content'])
            metadatas.append(doc['metadata'])
        
        # Add to collection
        self.collection.add(
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        return ids
    
    def search(self, query: str, n_results: int = 5, where: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Search for similar documents."""
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where
        )
        
        # Format results
        formatted_results = []
        if results['documents'] and results['documents'][0]:
            for i in range(len(results['documents'][0])):
                result = {
                    'id': results['ids'][0][i],
                    'content': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i] if results['distances'] else None
                }
                formatted_results.append(result)
        
        return formatted_results
    
    def delete_documents(self, ids: List[str]) -> bool:
        """Delete documents by IDs."""
        try:
            self.collection.delete(ids=ids)
            return True
        except Exception as e:
            print(f"Error deleting documents: {e}")
            return False
    
    def delete_by_source(self, source: str) -> bool:
        """Delete all documents from a specific source file."""
        try:
            self.collection.delete(where={"source": source})
            return True
        except Exception as e:
            print(f"Error deleting documents by source: {e}")
            return False
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection."""
        count = self.collection.count()
        return {
            'name': config.CHROMA_COLLECTION_NAME,
            'document_count': count,
            'persist_directory': config.CHROMA_PERSIST_DIRECTORY
        }
    
    def list_sources(self) -> List[str]:
        """List all unique source files in the database."""
        try:
            # Get all documents to extract unique sources
            results = self.collection.get()
            sources = set()
            
            if results['metadatas']:
                for metadata in results['metadatas']:
                    if 'source' in metadata:
                        sources.add(metadata['source'])
            
            return sorted(list(sources))
        except Exception as e:
            print(f"Error listing sources: {e}")
            return []
    
    def reset_database(self) -> bool:
        """Reset the entire database (delete all documents)."""
        try:
            self.client.delete_collection(config.CHROMA_COLLECTION_NAME)
            self.collection = self._get_or_create_collection()
            return True
        except Exception as e:
            print(f"Error resetting database: {e}")
            return False
    
    def get_documents_by_source(self, source: str) -> List[Dict[str, Any]]:
        """Get all documents from a specific source."""
        try:
            results = self.collection.get(where={"source": source})
            
            documents = []
            if results['documents']:
                for i in range(len(results['documents'])):
                    doc = {
                        'id': results['ids'][i],
                        'content': results['documents'][i],
                        'metadata': results['metadatas'][i]
                    }
                    documents.append(doc)
            
            return documents
        except Exception as e:
            print(f"Error getting documents by source: {e}")
            return []