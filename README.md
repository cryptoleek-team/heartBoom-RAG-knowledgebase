# Simple RAG System 🚀

A simple, powerful, and customizable Retrieval-Augmented Generation (RAG) system built with Python, OpenAI, and ChromaDB. Perfect for hackathons, demos, and production applications.

## ✨ Features

- **Multi-format Document Support**: PDF, TXT, CSV, Markdown, JSON
- **Vector Database**: ChromaDB for efficient similarity search
- **OpenAI Integration**: GPT models for intelligent responses
- **RESTful API**: FastAPI-based web server
- **Easy Integration**: Simple Python API and HTTP endpoints
- **Customizable**: Configurable chunking, embeddings, and models
- **Production Ready**: Error handling, logging, and validation

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Documents     │───▶│  Document        │───▶│   Text Chunks   │
│ (PDF,TXT,etc.)  │    │  Processor       │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                                          │
                                                          ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   User Query    │───▶│   RAG System     │◀───│  Vector Database│
│                 │    │                  │    │   (ChromaDB)    │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │                         ▲
                                ▼                         │
                       ┌──────────────────┐              │
                       │   OpenAI API     │──────────────┘
                       │  (Embeddings +   │
                       │   Chat Completion)│
                       └──────────────────┘
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd simple-rag

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-3.5-turbo
OPENAI_EMBEDDING_MODEL=text-embedding-ada-002
```

### 3. Run Example

```bash
python example_usage.py
```

### 4. Start API Server

```bash
python api_server.py
```

The API will be available at `http://localhost:8000`

## 📖 Usage

### Python API

```python
from rag_system import SimpleRAGSystem

# Initialize the system
rag = SimpleRAGSystem()

# Add a document
result = rag.add_document("path/to/your/document.pdf")
print(f"Added {result['chunks_added']} chunks")

# Query the system
response = rag.query("What is this document about?")
print(f"Answer: {response['answer']}")
print(f"Sources: {response['sources']}")
```

### REST API

#### Upload Document
```bash
curl -X POST "http://localhost:8000/upload" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@document.pdf"
```

#### Query Documents
```bash
curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{
       "question": "What is this document about?",
       "n_results": 5
     }'
```

#### List Documents
```bash
curl -X GET "http://localhost:8000/documents"
```

## 🔧 Configuration

Customize the system by modifying `config.py` or environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | - | Your OpenAI API key (required) |
| `OPENAI_MODEL` | `gpt-3.5-turbo` | OpenAI model for chat completion |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-ada-002` | Model for embeddings |
| `CHUNK_SIZE` | `1000` | Text chunk size for processing |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `CHROMA_PERSIST_DIRECTORY` | `./chroma_db` | ChromaDB storage directory |
| `API_HOST` | `0.0.0.0` | API server host |
| `API_PORT` | `8000` | API server port |
| `MAX_FILE_SIZE` | `10485760` | Max upload file size (10MB) |

## 📁 Project Structure

```
simple-rag/
├── config.py              # Configuration management
├── document_processor.py   # Document processing logic
├── vector_database.py      # ChromaDB integration
├── openai_client.py        # OpenAI API client
├── rag_system.py          # Main RAG system orchestrator
├── api_server.py          # FastAPI web server
├── example_usage.py       # Example usage script
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variables template
└── README.md             # This file
```

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/upload` | POST | Upload single document |
| `/upload-multiple` | POST | Upload multiple documents |
| `/query` | POST | Query documents with RAG |
| `/search` | POST | Search documents (no generation) |
| `/documents` | GET | List all documents |
| `/documents` | DELETE | Remove a document |
| `/status` | GET | System status and config |
| `/reset` | POST | Reset entire system |
| `/health` | GET | Health check |

## 🎯 Supported File Types

- **PDF** (`.pdf`) - Text extraction from PDF files
- **Text** (`.txt`) - Plain text files
- **Markdown** (`.md`, `.markdown`) - Markdown files
- **CSV** (`.csv`) - Comma-separated values
- **JSON** (`.json`) - JSON data files

## 🔍 How It Works

1. **Document Processing**: Files are processed and split into chunks
2. **Embedding Generation**: Text chunks are converted to vector embeddings
3. **Vector Storage**: Embeddings are stored in ChromaDB
4. **Query Processing**: User queries are embedded and matched against stored vectors
5. **Context Retrieval**: Most relevant chunks are retrieved
6. **Response Generation**: OpenAI generates responses using retrieved context

## 🛠️ Customization

### Adding New File Types

Extend `DocumentProcessor` in `document_processor.py`:

```python
def _process_your_format(self, file_path: Path) -> str:
    # Your processing logic here
    return extracted_text

# Add to supported_extensions
self.supported_extensions['.your_ext'] = self._process_your_format
```

### Custom Chunking Strategy

Modify the text splitter in `DocumentProcessor.__init__()`:

```python
self.text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=your_chunk_size,
    chunk_overlap=your_overlap,
    separators=["\n\n", "\n", ". ", " ", ""]
)
```

### Different Vector Database

Replace `VectorDatabase` class to use a different vector store (Pinecone, Weaviate, etc.)

## 🚨 Troubleshooting

### Common Issues

1. **OpenAI API Key Error**
   - Ensure your API key is set in `.env`
   - Check if the key has sufficient credits

2. **File Upload Fails**
   - Check file size limits
   - Verify file format is supported
   - Ensure upload directory exists

3. **ChromaDB Issues**
   - Delete `chroma_db` directory to reset
   - Check disk space

4. **Memory Issues**
   - Reduce `CHUNK_SIZE` for large documents
   - Process fewer documents at once

### Debug Mode

Set environment variable for detailed logging:

```bash
export LOG_LEVEL=DEBUG
python api_server.py
```

## 🔒 Security Considerations

- **API Keys**: Never commit API keys to version control
- **CORS**: Configure CORS properly for production
- **File Uploads**: Validate file types and sizes
- **Rate Limiting**: Implement rate limiting for production use
- **Authentication**: Add authentication for production deployments

## 🚀 Deployment

### Docker (Optional)

Create a `Dockerfile`:

```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["python", "api_server.py"]
```

### Production Deployment

1. Use a production WSGI server (Gunicorn)
2. Set up reverse proxy (Nginx)
3. Configure environment variables
4. Set up monitoring and logging
5. Implement backup strategy for vector database

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🆘 Support

For questions and support:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the example usage script

## 🎉 Acknowledgments

- OpenAI for the powerful language models
- ChromaDB for the vector database
- FastAPI for the web framework
- LangChain for text processing utilities

---

**Happy RAG-ing! 🚀**