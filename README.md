# RAG (Retrieval-Augmented Generation) Project

A comprehensive RAG implementation using LangChain, ChromaDB, and SentenceTransformers for document processing and semantic search.

## 🚀 Features

- **Document Processing**: Support for PDF and text file ingestion
- **Text Chunking**: Intelligent document splitting with configurable chunk size and overlap
- **Vector Embeddings**: Generate embeddings using SentenceTransformer models
- **Vector Storage**: Persistent vector database using ChromaDB
- **Semantic Search**: Query-based document retrieval with similarity scoring
- **Jupyter Notebooks**: Interactive exploration and development

## 📁 Project Structure

```
RAG/
├── data/
│   ├── pdf/                    # PDF documents for processing (add your own)
│   ├── text_files/             # Text documents
│   │   ├── machine_learning.txt
│   │   └── python_intro.txt
│   └── vector_store/           # ChromaDB persistent storage
│       ├── chroma.sqlite3
│       └── 98318031-80f4-4eb4-8efd-f0a64eca030b/
├── notebook/
│   ├── document.ipynb          # Document processing examples
│   └── pdf_loader.ipynb        # Complete RAG pipeline
├── main.py                     # Main application entry point
├── requirements.txt            # Python dependencies
├── pyproject.toml             # Project configuration
└── README.md                  # This file
```

## 🛠️ Installation

### Prerequisites

- Python 3.13+
- pip or uv package manager

### Setup

1. **Clone the repository**
   
2. **Install dependencies**
   ```bash
   # Using pip
   pip install -r requirements.txt
   
   # Or using uv (recommended)
   uv sync
   ```

3. **Verify installation**
   ```bash
   python main.py
   ```

## 📚 Usage

### Basic Usage

The project provides a complete RAG pipeline through Jupyter notebooks:

1. **Document Processing** (`notebook/document.ipynb`)
   - Load and process various document types
   - Text file processing with LangChain loaders
   - PDF processing with PyMuPDF

2. **Complete RAG Pipeline** (`notebook/pdf_loader.ipynb`)
   - End-to-end RAG implementation
   - Document chunking and embedding generation
   - Vector store creation and querying

### Key Components

#### 1. Document Processing
```python
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader

# Load PDF documents
loader = PyMuPDFLoader("path/to/document.pdf")
documents = loader.load()
```

#### 2. Text Chunking
```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(documents)
```

#### 3. Embedding Generation
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts)
```

#### 4. Vector Storage
```python
import chromadb

client = chromadb.PersistentClient(path="./data/vector_store")
collection = client.get_or_create_collection("documents")
```

#### 5. Document Retrieval
```python
# Query the vector store
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)
```

## 🔧 Configuration

### Environment Variables

Create a `.env` file for configuration:

```env
# Embedding model configuration
EMBEDDING_MODEL=all-MiniLM-L6-v2

# Vector store configuration
VECTOR_STORE_PATH=./data/vector_store
COLLECTION_NAME=pdf_documents

# Chunking configuration
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

### Customization

- **Chunk Size**: Adjust `chunk_size` parameter for different document types
- **Overlap**: Modify `chunk_overlap` for better context preservation
- **Embedding Model**: Change the SentenceTransformer model in `EmbeddingManager`
- **Vector Store**: Configure ChromaDB settings in `VectorStore` class

## 📊 Dependencies

### Core Dependencies
- `langchain` (>=0.3.27): Document processing and text splitting
- `langchain-community` (>=0.3.29): Community integrations
- `langchain-core` (>=0.3.75): Core LangChain functionality
- `pymupdf` (>=1.26.4): PDF processing
- `pypdf` (>=6.0.0): PDF text extraction
- `chromadb`: Vector database
- `sentence-transformers`: Embedding generation
- `scikit-learn`: Similarity calculations

### Development Dependencies
- `ipykernel` (>=6.30.1): Jupyter notebook support

## 🚀 Getting Started

1. **Prepare your documents**
   - Place PDF files in `data/pdf/`
   - Add text files to `data/text_files/`

2. **Run the pipeline**
   - Open `notebook/pdf_loader.ipynb`
   - Execute cells to process documents and create embeddings

3. **Query your documents**
   - Use the `RAGRetriever` class to search your documents
   - Adjust similarity thresholds and result counts as needed

## 📈 Performance

- **Embedding Model**: `all-MiniLM-L6-v2` (384 dimensions)
- **Chunk Size**: 1000 characters (configurable)
- **Overlap**: 200 characters (configurable)
- **Vector Store**: ChromaDB with persistent storage

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [LangChain](https://langchain.com/) for document processing framework
- [ChromaDB](https://www.trychroma.com/) for vector storage
- [SentenceTransformers](https://www.sbert.net/) for embedding generation
- [Hugging Face](https://huggingface.co/) for pre-trained models

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/your-username/RAG/issues) page
2. Create a new issue with detailed information
3. Contact the maintainers

---
