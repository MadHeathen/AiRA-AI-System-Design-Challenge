from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl
from typing import List, Optional
import redis
import json
from datetime import datetime, timezone
from motor.motor_asyncio import AsyncIOMotorClient
import os
from dotenv import load_dotenv
import asyncio
from concurrent.futures import ThreadPoolExecutor
from worker import RAGWorker

load_dotenv()

app = FastAPI(title="AiRA RAG Engine")

# Redis and MongoDB clients
redis_client = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", 6379)),
    db=0,
    decode_responses=True
)
mongo_client = AsyncIOMotorClient(os.getenv("MONGODB_URI", "mongodb://localhost:27017"))
db = mongo_client[os.getenv("MONGODB_DB", "rag_engine")]
urls_collection = db["urls"]

# Pydantic models
class IngestURLRequest(BaseModel):
    url: HttpUrl
class IngestURLResponse(BaseModel):
    job_id: str
    status: str
    message: str
class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 5
class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    metadata: dict
class JobStatus(BaseModel):
    job_id: str
    url: str
    status: str
    created_at: str
    completed_at: Optional[str]
    error: Optional[str]

# ------------------- Async Background Worker with Parallelism -------------------
worker = RAGWorker()
executor = ThreadPoolExecutor(max_workers=4)

async def background_worker_loop():
    """Async worker loop that runs multiple URL jobs in parallel using ThreadPoolExecutor"""
    print("Parallel async background worker started...")
    loop = asyncio.get_event_loop()
    while True:
        try:
            result = redis_client.blpop("url_queue", timeout=5)
            if result:
                _, job_json = result
                job_data = json.loads(job_json)
                # Schedule job in thread pool, non-blocking
                loop.run_in_executor(executor, worker.process_job, job_data)
            else:
                await asyncio.sleep(1)
        except Exception as e:
            print(f"Background worker error: {str(e)}")
            await asyncio.sleep(1)

# ------------------- FastAPI Lifespan -------------------
@app.on_event("startup")
async def startup_event():
    # MongoDB indexes
    await urls_collection.create_index("job_id", unique=True)
    await urls_collection.create_index("status")
    # Launch async parallel background worker
    asyncio.create_task(background_worker_loop())

# ------------------- API Endpoints -------------------
@app.get("/")
async def root():
    return {
        "service": "AiRA RAG Engine",
        "version": "1.0.0",
        "endpoints": {
            "ingest": "/ingest-url",
            "query": "/query",
            "status": "/status/{job_id}"
        }
    }

@app.post("/ingest-url", response_model=IngestURLResponse, status_code=202)
async def ingest_url(request: IngestURLRequest):
    try:
        url_str = str(request.url)
        job_id = f"job_{datetime.now(timezone.utc).timestamp()}_{hash(url_str) % 10000}"

        # MongoDB job metadata
        job_doc = {
            "job_id": job_id,
            "url": url_str,
            "status": "pending",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": None,
            "error": None
        }
        await urls_collection.insert_one(job_doc)

        # Push job to Redis queue
        redis_client.rpush("url_queue", json.dumps({"job_id": job_id, "url": url_str}))

        return IngestURLResponse(
            job_id=job_id,
            status="pending",
            message=f"URL queued for processing. Job ID: {job_id}"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to queue URL: {str(e)}")

@app.post("/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    try:
        from query_engine import QueryEngine
        query_engine = QueryEngine()
        result = await query_engine.query(request.question, request.top_k)

        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            metadata={
                "chunks_retrieved": len(result["sources"]),
                "query": request.question
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

@app.get("/status/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str):
    job = await urls_collection.find_one({"job_id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return JobStatus(**job)

@app.get("/stats")
async def get_stats():
    pipeline = [{"$group": {"_id": "$status", "count": {"$sum": 1}}}]
    stats = {}
    async for doc in urls_collection.aggregate(pipeline):
        stats[doc["_id"]] = doc["count"]
    queue_length = redis_client.llen("url_queue")
    return {"queue_length": queue_length, "jobs": stats, "total_jobs": sum(stats.values())}

# ------------------- Run -------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
