from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router as api_router
from backend.app.config import settings
from backend.app.db.session import init_db
from backend.app.services.prediction_service import prediction_service
from backend.app.services.s3_sync import sync_models_from_s3
@asynccontextmanager
async def lifespan(app: FastAPI):
    sync_models_from_s3()
    init_db()
    prediction_service.initialize()
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.3.0",
    description="Cloud-based Network Intrusion Detection System API",
    lifespan=lifespan,
)

import os

raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173",
)
allowed_origins = [origin.strip().rstrip("/") for origin in raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["system"])
def health():
    return {
        "status": "ok",
        "service": settings.app_name,
        "environment": settings.app_env,
        "models_loaded": prediction_service.models is not None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


app.include_router(api_router, prefix="/api/v1")