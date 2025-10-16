import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

class QueryEngine:
    def __init__(self):
        # Load embedding model
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Load FAISS index
        self.index_path = "faiss_index.bin"
        self.metadata_path = "faiss_metadata.pkl"
        
        if not os.path.exists(self.index_path):
            raise Exception("FAISS index not found. Please ingest some URLs first.")
        
        self.index = faiss.read_index(self.index_path)
        with open(self.metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        
        # Initialize Groq client
        self.groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    
    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for search query"""
        embedding = self.embedding_model.encode([query], convert_to_numpy=True)
        return embedding.astype('float32')
    
    def search_similar_chunks(self, query_embedding: np.ndarray, top_k: int = 5):
        """Search FAISS index for similar chunks"""
        if self.index.ntotal == 0:
            return []
        
        # Ensure top_k doesn't exceed available vectors
        k = min(top_k, self.index.ntotal)
        
        # Search
        distances, indices = self.index.search(query_embedding, k)
        
        # Retrieve metadata for results
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.metadata):
                chunk_data = self.metadata[idx].copy()
                chunk_data['distance'] = float(distance)
                chunk_data['rank'] = i + 1
                results.append(chunk_data)
        
        return results
    
    def generate_answer(self, query: str, context_chunks: list) -> str:
        """Generate answer using Groq LLM"""
        if not context_chunks:
            return "I don't have enough information to answer this question. Please ingest some URLs first."
        
        # Build context from chunks
        context = "\n\n".join([
            f"[Source {i+1} from {chunk['url']}]:\n{chunk['text']}"
            for i, chunk in enumerate(context_chunks)
        ])
        
        # Create prompt
        prompt = f"""You are a helpful AI assistant that answers questions based on the provided context.

Context from web sources:
{context}

Question: {query}

Instructions:
- Answer the question based ONLY on the information provided in the context above
- If the context doesn't contain enough information to answer the question, say so
- Be concise and accurate
- Cite which source(s) you're using when relevant

Answer:"""
        
        try:
            # Call Groq API
            response = self.groq_client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that answers questions based on provided context. Always be factual and cite your sources."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3,
                max_tokens=1024
            )
            
            answer = response.choices[0].message.content.strip()
            return answer
            
        except Exception as e:
            return f"Error generating answer: {str(e)}"
    
    async def query(self, question: str, top_k: int = 5) -> dict:
        """Main query method"""
        # Embed query
        query_embedding = self.embed_query(question)
        
        # Search for similar chunks
        similar_chunks = self.search_similar_chunks(query_embedding, top_k)
        
        # Generate answer
        answer = self.generate_answer(question, similar_chunks)
        
        # Format sources
        sources = [
            {
                "url": chunk['url'],
                "text": chunk['text'][:200] + "..." if len(chunk['text']) > 200 else chunk['text'],
                "rank": chunk['rank'],
                "relevance_score": float(1 / (1 + chunk['distance']))  # Convert distance to similarity
            }
            for chunk in similar_chunks
        ]
        
        return {
            "answer": answer,
            "sources": sources
        }