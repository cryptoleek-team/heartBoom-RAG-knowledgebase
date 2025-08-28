import os
import shutil
from typing import List, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import json
from pydantic import BaseModel
from pathlib import Path
from rag_system import SimpleRAGSystem
from config import config

# Initialize FastAPI app
app = FastAPI(
    title="Simple RAG System API",
    description="A simple RAG (Retrieval-Augmented Generation) system API for document processing and querying",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG system
rag_system = SimpleRAGSystem()

# Pydantic models for request/response
class QueryRequest(BaseModel):
    question: str
    n_results: Optional[int] = 5
    source_filter: Optional[str] = None
    include_context: Optional[bool] = True

class SearchRequest(BaseModel):
    query: str
    n_results: Optional[int] = 10

class DocumentResponse(BaseModel):
    success: bool
    message: str
    file_path: Optional[str] = None
    chunks_added: Optional[int] = None

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Simple RAG System API",
        "version": "1.0.0",
        "endpoints": {
            "upload": "/upload",
            "query": "/query",
            "query-stream": "/query-stream",
            "search": "/search",
            "documents": "/documents",
            "status": "/status",
            "reset": "/reset"
        }
    }

@app.post("/upload", response_model=DocumentResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document."""
    try:
        # Check file size
        if file.size and file.size > config.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size is {config.MAX_FILE_SIZE} bytes"
            )
        
        # Check file extension
        file_extension = Path(file.filename).suffix.lower()
        if not rag_system.document_processor.is_supported_file(file.filename):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {file_extension}. Supported types: {rag_system.document_processor.get_supported_extensions()}"
            )
        
        # Save uploaded file
        file_path = os.path.join(config.UPLOAD_DIRECTORY, file.filename)
        
        # Handle duplicate filenames
        counter = 1
        original_path = file_path
        while os.path.exists(file_path):
            name_part = Path(original_path).stem
            extension = Path(original_path).suffix
            file_path = os.path.join(config.UPLOAD_DIRECTORY, f"{name_part}_{counter}{extension}")
            counter += 1
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process document
        result = rag_system.add_document(file_path)
        
        if result["success"]:
            return DocumentResponse(
                success=True,
                message=result["message"],
                file_path=file_path,
                chunks_added=result["chunks_added"]
            )
        else:
            # Clean up file if processing failed
            if os.path.exists(file_path):
                os.remove(file_path)
            raise HTTPException(status_code=400, detail=result["message"])
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/upload-multiple")
async def upload_multiple_documents(files: List[UploadFile] = File(...)):
    """Upload and process multiple documents."""
    results = []
    
    for file in files:
        try:
            # Check file size
            if file.size and file.size > config.MAX_FILE_SIZE:
                results.append({
                    "filename": file.filename,
                    "success": False,
                    "message": f"File too large. Maximum size is {config.MAX_FILE_SIZE} bytes"
                })
                continue
            
            # Check file extension
            if not rag_system.document_processor.is_supported_file(file.filename):
                results.append({
                    "filename": file.filename,
                    "success": False,
                    "message": f"Unsupported file type: {Path(file.filename).suffix}"
                })
                continue
            
            # Save and process file
            file_path = os.path.join(config.UPLOAD_DIRECTORY, file.filename)
            
            # Handle duplicate filenames
            counter = 1
            original_path = file_path
            while os.path.exists(file_path):
                name_part = Path(original_path).stem
                extension = Path(original_path).suffix
                file_path = os.path.join(config.UPLOAD_DIRECTORY, f"{name_part}_{counter}{extension}")
                counter += 1
            
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            result = rag_system.add_document(file_path)
            results.append({
                "filename": file.filename,
                "success": result["success"],
                "message": result["message"],
                "chunks_added": result.get("chunks_added", 0)
            })
            
            if not result["success"] and os.path.exists(file_path):
                os.remove(file_path)
        
        except Exception as e:
            results.append({
                "filename": file.filename,
                "success": False,
                "message": f"Error processing file: {str(e)}"
            })
    
    return {"results": results}

@app.post("/query")
async def query_documents(request: QueryRequest):
    """Query the RAG system with a question."""
    try:
        result = rag_system.query(
            question=request.question,
            n_results=request.n_results,
            source_filter=request.source_filter,
            include_context=request.include_context
        )
        
        if result["success"]:
            return result
        else:
            raise HTTPException(status_code=400, detail=result.get("error", "Query failed"))
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/query-stream")
async def query_documents_stream(request: QueryRequest):
    """Query the RAG system with a question and stream the response."""
    def generate_stream():
        try:
            for chunk in rag_system.query_stream(
                question=request.question,
                n_results=request.n_results,
                source_filter=request.source_filter,
                include_context=request.include_context
            ):
                yield f"data: {json.dumps(chunk)}\n\n"
        except Exception as e:
            error_chunk = {
                "success": False,
                "error": str(e),
                "type": "error"
            }
            yield f"data: {json.dumps(error_chunk)}\n\n"
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream"
        }
    )

@app.post("/search")
async def search_documents(request: SearchRequest):
    """Search for documents without generating a response."""
    try:
        result = rag_system.search_documents(
            query=request.query,
            n_results=request.n_results
        )
        
        if result["success"]:
            return result
        else:
            raise HTTPException(status_code=400, detail=result.get("error", "Search failed"))
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/documents")
async def list_documents():
    """List all documents in the RAG system."""
    try:
        result = rag_system.list_documents()
        
        if result["success"]:
            return result
        else:
            raise HTTPException(status_code=500, detail=result.get("error", "Failed to list documents"))
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.delete("/documents")
async def remove_document(file_path: str = Query(..., description="Path of the document to remove")):
    """Remove a document from the RAG system."""
    try:
        result = rag_system.remove_document(file_path)
        
        if result["success"]:
            # Also remove the physical file if it exists
            if os.path.exists(file_path):
                os.remove(file_path)
            return result
        else:
            raise HTTPException(status_code=400, detail=result["message"])
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/status")
async def get_system_status():
    """Get system status and configuration."""
    try:
        result = rag_system.get_system_status()
        
        if result["success"]:
            return result
        else:
            raise HTTPException(status_code=500, detail=result.get("error", "Failed to get system status"))
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/reset")
async def reset_system():
    """Reset the entire RAG system (delete all documents)."""
    try:
        result = rag_system.reset_system()
        
        if result["success"]:
            # Also clean up uploaded files
            if os.path.exists(config.UPLOAD_DIRECTORY):
                for file in os.listdir(config.UPLOAD_DIRECTORY):
                    file_path = os.path.join(config.UPLOAD_DIRECTORY, file)
                    if os.path.isfile(file_path):
                        os.remove(file_path)
            
            return result
        else:
            raise HTTPException(status_code=500, detail=result["message"])
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "message": "RAG system is running"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api_server:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=True
    )