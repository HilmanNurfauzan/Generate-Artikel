from fastapi import FastAPI
from app.routes import upload, articles, batches, ingest
from app.core.logger import setup_logging, get_logger

# Inisialisasi logging saat modul dimuat (sebelum request pertama)
setup_logging()
logger = get_logger("main")


app = FastAPI(
    title="SEO Content Pipeline",
    description="Pipeline otomatis generate draft artikel SEO dari Excel",
    version="1.0.0",
)

app.include_router(upload.router, prefix="/api", tags=["Upload"])
app.include_router(articles.router, prefix="/api", tags=["Articles"])
app.include_router(batches.router)
app.include_router(ingest.router)


@app.on_event("startup")
def on_startup():
    logger.info("SEO Content Pipeline started")


@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "SEO Content Pipeline is running"}
