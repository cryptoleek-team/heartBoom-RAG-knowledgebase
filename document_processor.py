import os
import csv
import json
from typing import List, Dict, Any
from pathlib import Path
import PyPDF2
import pandas as pd
import markdown
from bs4 import BeautifulSoup
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config import config

class DocumentProcessor:
    """Handles processing of various document formats for RAG system."""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Supported file extensions
        self.supported_extensions = {
            '.pdf': self._process_pdf,
            '.txt': self._process_txt,
            '.csv': self._process_csv,
            '.md': self._process_markdown,
            '.markdown': self._process_markdown,
            '.json': self._process_json
        }
    
    def process_file(self, file_path: str) -> List[Dict[str, Any]]:
        """Process a file and return chunks with metadata."""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = file_path.suffix.lower()
        
        if extension not in self.supported_extensions:
            raise ValueError(f"Unsupported file type: {extension}")
        
        # Extract text using appropriate processor
        text_content = self.supported_extensions[extension](file_path)
        
        # Split text into chunks
        chunks = self.text_splitter.split_text(text_content)
        
        # Create documents with metadata
        documents = []
        for i, chunk in enumerate(chunks):
            doc = {
                'content': chunk,
                'metadata': {
                    'source': str(file_path),
                    'filename': file_path.name,
                    'file_type': extension,
                    'chunk_index': i,
                    'total_chunks': len(chunks)
                }
            }
            documents.append(doc)
        
        return documents
    
    def _process_pdf(self, file_path: Path) -> str:
        """Extract text from PDF file."""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            raise ValueError(f"Error processing PDF {file_path}: {str(e)}")
        
        return text.strip()
    
    def _process_txt(self, file_path: Path) -> str:
        """Extract text from TXT file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as file:
                return file.read()
    
    def _process_csv(self, file_path: Path) -> str:
        """Convert CSV to text format."""
        try:
            df = pd.read_csv(file_path)
            
            # Convert DataFrame to a readable text format
            text_parts = []
            text_parts.append(f"CSV File: {file_path.name}\n")
            text_parts.append(f"Columns: {', '.join(df.columns)}\n")
            text_parts.append(f"Total rows: {len(df)}\n\n")
            
            # Add each row as structured text
            for index, row in df.iterrows():
                row_text = f"Row {index + 1}:\n"
                for col, value in row.items():
                    row_text += f"  {col}: {value}\n"
                row_text += "\n"
                text_parts.append(row_text)
            
            return "".join(text_parts)
        except Exception as e:
            raise ValueError(f"Error processing CSV {file_path}: {str(e)}")
    
    def _process_markdown(self, file_path: Path) -> str:
        """Convert Markdown to plain text."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                md_content = file.read()
            
            # Convert markdown to HTML then to plain text
            html = markdown.markdown(md_content)
            soup = BeautifulSoup(html, 'html.parser')
            
            # Get text and preserve some structure
            text = soup.get_text(separator='\n')
            
            # Clean up extra whitespace
            lines = [line.strip() for line in text.split('\n')]
            text = '\n'.join(line for line in lines if line)
            
            return text
        except Exception as e:
            raise ValueError(f"Error processing Markdown {file_path}: {str(e)}")
    
    def _process_json(self, file_path: Path) -> str:
        """Convert JSON to readable text format."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
            
            # Convert JSON to readable text
            def json_to_text(obj, prefix=""):
                text_parts = []
                if isinstance(obj, dict):
                    for key, value in obj.items():
                        if isinstance(value, (dict, list)):
                            text_parts.append(f"{prefix}{key}:")
                            text_parts.append(json_to_text(value, prefix + "  "))
                        else:
                            text_parts.append(f"{prefix}{key}: {value}")
                elif isinstance(obj, list):
                    for i, item in enumerate(obj):
                        text_parts.append(f"{prefix}Item {i + 1}:")
                        text_parts.append(json_to_text(item, prefix + "  "))
                else:
                    text_parts.append(f"{prefix}{obj}")
                return "\n".join(text_parts)
            
            return f"JSON File: {file_path.name}\n\n" + json_to_text(data)
        except Exception as e:
            raise ValueError(f"Error processing JSON {file_path}: {str(e)}")
    
    def get_supported_extensions(self) -> List[str]:
        """Return list of supported file extensions."""
        return list(self.supported_extensions.keys())
    
    def is_supported_file(self, file_path: str) -> bool:
        """Check if file type is supported."""
        extension = Path(file_path).suffix.lower()
        return extension in self.supported_extensions