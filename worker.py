import redis
import json
import time
from datetime import datetime
from pymongo import MongoClient
import requests
from bs4 import BeautifulSoup
import numpy as np
import faiss
import pickle
import os
from groq import Groq
from sentence_transformers import SentenceTransformer
from typing import List
from dotenv import load_dotenv

load_dotenv()

class RAGWorker:
    def __init__(self):
        # Redis client
        self.redis_client = redis.Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", 6379)),
            db=0,
            decode_responses=True
        )
        
        # MongoDB client
        self.mongo_client = MongoClient(os.getenv("MONGODB_URI", "mongodb://localhost:27017"))
        self.db = self.mongo_client[os.getenv("MONGODB_DB", "rag_engine")]
        self.urls_collection = self.db["urls"]
        self.chunks_collection = self.db["chunks"]
        
        # Embedding model
        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embedding_dim = 384
        
        # FAISS index
        self.index_path = "faiss_index.bin"
        self.metadata_path = "faiss_metadata.pkl"
        self.load_or_create_index()
        
        print("Worker initialized successfully")
    
    def load_or_create_index(self):
        """Load existing FAISS index or create new one"""
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            print("Loading existing FAISS index...")
            self.index = faiss.read_index(self.index_path)
            with open(self.metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
        else:
            print("Creating new FAISS index...")
            self.index = faiss.IndexFlatL2(self.embedding_dim)
            self.metadata = []
    
    def save_index(self):
        """Save FAISS index and metadata"""
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
    
    def fetch_content(self, url: str) -> str:
        """Fetch and clean web content"""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            
            # Get text
            text = soup.get_text()
            
            # Clean text
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            return text
            
        except Exception as e:
            raise Exception(f"Failed to fetch content: {str(e)}")
    
    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            if len(chunk.strip()) > 50:  # Minimum chunk size
                chunks.append(chunk)
        
        return chunks
    
    def embed_chunks(self, chunks: List[str]) -> np.ndarray:
        """Generate embeddings for text chunks"""
        embeddings = self.embedding_model.encode(chunks, convert_to_numpy=True)
        return embeddings.astype('float32')
    
    def process_job(self, job_data: dict):
        """Process a single URL ingestion job"""
        job_id = job_data['job_id']
        url = job_data['url']
        
        try:
            print(f"Processing job {job_id}: {url}")
            
            # Update status to processing
            self.urls_collection.update_one(
                {"job_id": job_id},
                {"$set": {"status": "processing"}}
            )
            
            # Fetch content
            print(f"Fetching content from {url}")
            content = self.fetch_content(url)
            
            # Chunk text
            print(f"Chunking text ({len(content)} characters)")
            chunks = self.chunk_text(content)
            print(f"Created {len(chunks)} chunks")
            
            if not chunks:
                raise Exception("No content extracted from URL")
            
            # Generate embeddings
            print(f"Generating embeddings")
            embeddings = self.embed_chunks(chunks)
            
            # Store in FAISS
            print(f"Storing in FAISS index")
            start_idx = self.index.ntotal
            self.index.add(embeddings)
            
            # Store chunk metadata
            chunk_docs = []
            for i, chunk in enumerate(chunks):
                chunk_doc = {
                    "job_id": job_id,
                    "url": url,
                    "chunk_index": i,
                    "faiss_index": start_idx + i,
                    "text": chunk,
                    "created_at": datetime.utcnow().isoformat()
                }
                chunk_docs.append(chunk_doc)
                self.metadata.append(chunk_doc)
            
            self.chunks_collection.insert_many(chunk_docs)
            
            # Save FAISS index
            self.save_index()
            
            # Update job status to completed
            self.urls_collection.update_one(
                {"job_id": job_id},
                {
                    "$set": {
                        "status": "completed",
                        "completed_at": datetime.utcnow().isoformat(),
                        "chunks_count": len(chunks)
                    }
                }
            )
            
            print(f"Job {job_id} completed successfully")
            
        except Exception as e:
            error_msg = str(e)
            print(f"Job {job_id} failed: {error_msg}")
            
            # Update job status to failed
            self.urls_collection.update_one(
                {"job_id": job_id},
                {
                    "$set": {
                        "status": "failed",
                        "completed_at": datetime.utcnow().isoformat(),
                        "error": error_msg
                    }
                }
            )
    
    def run(self):
        """Main worker loop"""
        print("Worker started, waiting for jobs...")
        
        while True:
            try:
                # Block and wait for jobs (BLPOP with timeout)
                result = self.redis_client.blpop("url_queue", timeout=5)
                
                if result:
                    _, job_json = result
                    job_data = json.loads(job_json)
                    self.process_job(job_data)
                    
            except KeyboardInterrupt:
                print("\nShutting down worker...")
                break
            except Exception as e:
                print(f"Worker error: {str(e)}")
                time.sleep(1)

# Can be run directly
if __name__ == "__main__":
    worker = RAGWorker()
    worker.run()