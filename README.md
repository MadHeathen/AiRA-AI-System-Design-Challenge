# AiRA RAG Engine - Scalable Web-Aware Knowledge System

A production-ready, asynchronous RAG (Retrieval-Augmented Generation) system that ingests web content and provides intelligent, grounded answers using semantic search and LLM-powered generation.

## 🏗️ Architecture Overview

```
┌─────────────┐      ┌──────────────┐      ┌─────────────┐
│   FastAPI   │─────▶│ Redis Queue  │─────▶│   Worker    │
│   (API)     │      │              │      │  (Process)  │
└─────────────┘      └──────────────┘      └─────────────┘
       │                                           │
       │                                           │
       ▼                                           ▼
┌─────────────┐                           ┌─────────────┐
│  MongoDB    │◀──────────────────────────│   FAISS     │
│  (Metadata) │                           │ (Vectors)   │
└─────────────┘                           └─────────────┘
                                                 │
                                                 ▼
                                          ┌─────────────┐
                                          │ Groq LLM    │
                                          │ (Answers)   │
                                          └─────────────┘
```

### Key Components

1. **FastAPI Application** (`app.py`): REST API server handling ingestion and query requests
2. **Background Worker** (`worker.py`): Asynchronous job processor for URL ingestion
3. **Query Engine** (`query_engine.py`): Semantic search and answer generation
4. **Redis**: Message queue for job distribution
5. **MongoDB**: Metadata and job status tracking
6. **FAISS**: High-performance vector similarity search
7. **Groq API**: LLM for generating grounded answers

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Redis Server
- MongoDB
- Groq API Key

### Installation

1. **Clone and setup environment**:
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

2. **Configure environment variables**:
```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

3. **Start services**:

**Terminal 1 - Redis** (if not running as service):
```bash
redis-server
```

**Terminal 2 - MongoDB** (if not running as service):
```bash
mongod --dbpath /path/to/data
```

**Terminal 3 - FastAPI Server**:
```bash
python app.py
```

**Terminal 4 - Worker Process**:
```bash
python worker.py
```

### Basic Usage

**1. Ingest a URL**:
```bash
curl -X POST http://localhost:8000/ingest-url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://en.wikipedia.org/wiki/Artificial_intelligence"}'
```

Response:
```json
{
  "job_id": "job_1234567890.123_5678",
  "status": "pending",
  "message": "URL queued for processing. Job ID: job_1234567890.123_5678"
}
```

**2. Check job status**:
```bash
curl http://localhost:8000/status/job_1234567890.123_5678
```

**3. Query the knowledge base**:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is artificial intelligence?", "top_k": 5}'
```

Response:
```json
{
  "answer": "Based on the sources, artificial intelligence...",
  "sources": [
    {
      "url": "https://en.wikipedia.org/wiki/Artificial_intelligence",
      "text": "Artificial intelligence is...",
      "rank": 1,
      "relevance_score": 0.89
    }
  ],
  "metadata": {
    "chunks_retrieved": 5,
    "query": "What is artificial intelligence?"
  }
}
```

**4. Get system statistics**:
```bash
curl http://localhost:8000/stats
```

## 📊 API Documentation

### Endpoints

#### `POST /ingest-url`
Submit a URL for asynchronous processing.

**Request**:
```json
{
  "url": "https://example.com/article"
}
```

**Response** (202 Accepted):
```json
{
  "job_id": "job_xxx",
  "status": "pending",
  "message": "URL queued for processing"
}
```

#### `POST /query`
Query the knowledge base with a question.

**Request**:
```json
{
  "question": "Your question here",
  "top_k": 5  // Optional, default: 5
}
```

**Response** (200 OK):
```json
{
  "answer": "Generated answer...",
  "sources": [...],
  "metadata": {...}
}
```

#### `GET /status/{job_id}`
Check ingestion job status.

**Response**:
```json
{
  "job_id": "job_xxx",
  "url": "https://example.com",
  "status": "completed",  // or "pending", "processing", "failed"
  "created_at": "2025-10-16T12:00:00",
  "completed_at": "2025-10-16T12:01:30",
  "error": null
}
```

#### `GET /stats`
Get system statistics.

**Response**:
```json
{
  "queue_length": 3,
  "jobs": {
    "completed": 45,
    "pending": 3,
    "processing": 1,
    "failed": 2
  },
  "total_jobs": 51
}
```

## 🗄️ Data Models

### MongoDB Schema

**URLs Collection** (`urls`):
```javascript
{
  job_id: String (unique),
  url: String,
  status: String,  // "pending", "processing", "completed", "failed"
  created_at: ISODate,
  completed_at: ISODate,
  error: String,
  chunks_count: Number
}
```

**Chunks Collection** (`chunks`):
```javascript
{
  job_id: String,
  url: String,
  chunk_index: Number,
  faiss_index: Number,  // Index in FAISS vector store
  text: String,
  created_at: ISODate
}
```

### FAISS Index

- **Type**: IndexFlatL2 (L2 distance for similarity)
- **Dimension**: 384 (from all-MiniLM-L6-v2 embeddings)
- **Storage**: Local files (`faiss_index.bin`, `faiss_metadata.pkl`)

## 🔄 Workflow

### Ingestion Pipeline

1. **API receives URL** → Validates and creates job ID
2. **Job stored in MongoDB** → Status: "pending"
3. **Job pushed to Redis queue** → RPUSH to `url_queue`
4. **Worker picks up job** → BLPOP from queue
5. **Content fetched** → HTTP request + BeautifulSoup cleaning
6. **Text chunked** → 500-word chunks with 50-word overlap
7. **Embeddings generated** → SentenceTransformer (384-dim vectors)
8. **Stored in FAISS + MongoDB** → Vectors + metadata
9. **Status updated** → "completed" or "failed"

### Query Pipeline

1. **Query received** → User question submitted
2. **Query embedded** → SentenceTransformer encoding
3. **Vector search** → FAISS similarity search (top-k)
4. **Context retrieved** → Relevant chunks fetched
5. **LLM generation** → Groq API with context
6. **Response returned** → Answer + sources + metadata

## 🎯 Design Decisions

### Why FAISS?
- **Performance**: 1M+ vector search in milliseconds
- **Scalability**: Easily handle millions of documents
- **No external service**: Self-contained, no cloud dependencies
- **Battle-tested**: Used by Meta in production

### Why MongoDB?
- **Flexible schema**: Easy to evolve metadata structure
- **Indexing**: Fast job lookup and status queries
- **Document model**: Natural fit for job/chunk metadata
- **Async support**: Native async driver (Motor)

### Why Redis for Queue?
- **Reliability**: BLPOP ensures no job loss
- **Simplicity**: Easy to implement and monitor
- **Performance**: Handle thousands of jobs/second
- **Standard**: Industry-standard message queue

### Why Groq?
- **Speed**: Fastest inference (up to 750 tokens/sec)
- **Quality**: Uses Llama models (state-of-the-art)
- **Cost-effective**: Free tier + affordable pricing
- **Simple API**: Drop-in replacement for OpenAI

### Chunking Strategy
- **Size**: 500 words with 50-word overlap
- **Rationale**: Balance between context and granularity
- **Overlap**: Ensures no information lost at boundaries
- **Filtering**: Minimum 50 characters to avoid noise

### Embedding Model
- **Model**: `all-MiniLM-L6-v2`
- **Dimension**: 384 (good balance of quality/speed)
- **Speed**: ~1000 sentences/second on CPU
- **Quality**: High semantic understanding

## 📈 Scalability Considerations

### Current Design (Single Machine)
- **Throughput**: ~100 URLs/hour (depends on content size)
- **Storage**: Limited by disk (FAISS + MongoDB)
- **Concurrent queries**: ~50-100/second

### Scaling Strategies

**Horizontal Scaling**:
1. **Multiple workers**: Run N worker processes consuming from same Redis queue
2. **Load balancing**: Put FastAPI behind Nginx/HAProxy
3. **Distributed FAISS**: Use FAISS sharding or switch to Qdrant/Weaviate
4. **MongoDB replica set**: Read replicas for query endpoints
5. **Redis cluster**: For high-availability queue

**Vertical Scaling**:
1. **GPU acceleration**: Use FAISS-GPU for faster search
2. **Larger models**: Better embeddings (768-dim models)
3. **More RAM**: Keep entire index in memory

### Performance Optimizations

1. **Caching**: Add Redis cache for frequent queries
2. **Batch processing**: Process multiple URLs in parallel
3. **Index optimization**: Use IVF or HNSW indexes for large datasets
4. **Connection pooling**: Reuse MongoDB/Redis connections
5. **Async processing**: Leverage Python asyncio fully

## 🧪 Testing

### Manual Testing

**Test ingestion**:
```bash
# Ingest multiple URLs
curl -X POST http://localhost:8000/ingest-url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://en.wikipedia.org/wiki/Machine_learning"}'

curl -X POST http://localhost:8000/ingest-url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://en.wikipedia.org/wiki/Deep_learning"}'
```

**Test queries**:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between machine learning and deep learning?"}'
```

**Monitor stats**:
```bash
watch -n 2 'curl -s http://localhost:8000/stats'
```

### Error Handling

The system handles various error scenarios:

1. **Invalid URLs**: Returns 422 validation error
2. **Fetch failures**: Job marked as failed with error message
3. **Empty content**: Job fails gracefully
4. **FAISS not initialized**: Query returns informative error
5. **Groq API errors**: Captured and returned to user

## 🔐 Security Considerations

### Current Implementation
- ✅ Input validation (Pydantic models)
- ✅ URL validation (HttpUrl type)
- ✅ Error handling (no stack traces exposed)
- ✅ Environment variables for secrets

### Production Recommendations
- 🔒 Add API authentication (JWT tokens)
- 🔒 Rate limiting (per user/IP)
- 🔒 HTTPS/TLS encryption
- 🔒 Request size limits
- 🔒 URL whitelist/blacklist
- 🔒 CORS configuration
- 🔒 Input sanitization for MongoDB injection

## 📝 Configuration

### Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GROQ_API_KEY` | Yes | - | Your Groq API key |
| `GROQ_MODEL` | No | `llama-3.3-70b-versatile` | Groq model to use |
| `REDIS_HOST` | No | `localhost` | Redis server host |
| `REDIS_PORT` | No | `6379` | Redis server port |
| `MONGODB_URI` | No | `mongodb://localhost:27017` | MongoDB connection URI |
| `MONGODB_DB` | No | `rag_engine` | MongoDB database name |
| `API_HOST` | No | `0.0.0.0` | API server host |
| `API_PORT` | No | `8000` | API server port |

### Tuning Parameters

In `worker.py`:
- `chunk_size`: 500 words (adjust for your content)
- `overlap`: 50 words (prevent context loss)
- `timeout`: 30 seconds (URL fetch timeout)

In `query_engine.py`:
- `top_k`: 5 chunks (more = better context but slower)
- `temperature`: 0.3 (lower = more factual)
- `max_tokens`: 1024 (answer length limit)


## 📦 Production Deployment

### Docker Setup (Optional)

Create `docker-compose.yml`:
```yaml
version: '3.8'
services:
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
  
  mongodb:
    image: mongo:7
    ports:
      - "27017:27017"
    volumes:
      - mongo_data:/data/db
  
  api:
    build: .
    ports:
      - "8000:8000"
    depends_on:
      - redis
      - mongodb
    environment:
      - REDIS_HOST=redis
      - MONGODB_URI=mongodb://mongodb:27017
  
  worker:
    build: .
    command: python worker.py
    depends_on:
      - redis
      - mongodb
    environment:
      - REDIS_HOST=redis
      - MONGODB_URI=mongodb://mongodb:27017

volumes:
  mongo_data:
```

### Systemd Services

Create `/etc/systemd/system/rag-api.service`:
```ini
[Unit]
Description=RAG Engine API
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/rag-engine
Environment="PATH=/opt/rag-engine/venv/bin"
ExecStart=/opt/rag-engine/venv/bin/python app.py
Restart=always

[Install]
WantedBy=multi-user.target
```

Create `/etc/systemd/system/rag-worker.service`:
```ini
[Unit]
Description=RAG Engine Worker
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/rag-engine
Environment="PATH=/opt/rag-engine/venv/bin"
ExecStart=/opt/rag-engine/venv/bin/python worker.py
Restart=always

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl enable rag-api rag-worker
sudo systemctl start rag-api rag-worker
```

## 🎓 Learning Resources

### Understanding RAG
- [RAG Paper](https://arxiv.org/abs/2005.11401)
- [Vector Search Explained](https://www.pinecone.io/learn/vector-search/)
- [Chunking Strategies](https://www.pinecone.io/learn/chunking-strategies/)

### Tools Documentation
- [FAISS Wiki](https://github.com/facebookresearch/faiss/wiki)
- [FastAPI Docs](https://fastapi.tiangolo.com/)
- [Groq API Docs](https://console.groq.com/docs)
- [Sentence Transformers](https://www.sbert.net/)

## 🤝 Contributing

This is a technical challenge submission, but suggestions for improvements:

1. **Better chunking**: Implement semantic chunking
2. **Query optimization**: Add query expansion/rewriting
3. **Multi-language**: Support non-English content
4. **Incremental updates**: Re-index changed URLs
5. **Advanced retrieval**: Hybrid search (keyword + semantic)

## 📄 License

This project is submitted as part of the AiRA AI Engineer technical challenge.

## 🙋 Support

For questions about this implementation:
- Review the code comments in each file
- Examine the API documentation

---

**Note** Help from LLMs were used to create this README file.

**Built with ❤️ for AiRA** | System Design Challenge 2025