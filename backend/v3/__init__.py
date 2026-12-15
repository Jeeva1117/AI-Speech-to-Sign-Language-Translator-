"""
Additive V3 API Package for SignAI (Stage 3D Integration).
Preserves all legacy FastAPI routes while exposing versioned /v3 endpoints.
"""
from .router import v3_router

__all__ = ["v3_router"]
