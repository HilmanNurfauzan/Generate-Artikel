from fastapi import FastAPI
from app.routes import upload, articles, batches, ingest


app = FastAPI(
    title="SEO Content Pipeline",
    description="Pipeline otomatis generate draft artikel SEO dari Excel",
    version="1.0.0",
)

app.include_router(upload.router, prefix="/api", tags=["Upload"])
app.include_router(articles.router, prefix="/api", tags=["Articles"])
app.include_router(batches.router)
app.include_router(ingest.router)



@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "SEO Content Pipeline is running"}
