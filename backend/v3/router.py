"""Combined FastAPI APIRouter for SignAI Stage 3D V3 Architecture."""
from fastapi import APIRouter, Depends

from .audio_routes import router as audio_router
from .dependencies import V3Container, get_v3_container
from .request_routes import router as request_router
from .schemas import V3HealthResponse
from .text_routes import router as text_router
from .websocket_routes import router as ws_router

v3_router = APIRouter(prefix="/v3")


@v3_router.get("/health", response_model=V3HealthResponse, tags=["V3 Health"])
async def v3_health_check(c: V3Container = Depends(get_v3_container)) -> V3HealthResponse:
    return V3HealthResponse(
        status="ok",
        stage3c_reused=True,
        avatar_integration_status="MOCK_CONSUMER_BOUNDARY_REAL_AVATAR_DEFERRED",
        whisper_lock_initialized=(c.whisper_lock is not None),
    )


v3_router.include_router(text_router)
v3_router.include_router(audio_router)
v3_router.include_router(request_router)
v3_router.include_router(ws_router)
