from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.routers.agent import router as agent_router
from app.routers.supply_chain import router as supply_chain_router

app = FastAPI(title="AI Supply Chain Optimizer")
app.include_router(supply_chain_router)
app.include_router(agent_router)

DASHBOARD_HTML = Path("app/static/index.html")

if Path("docs/images").exists():
    app.mount("/images", StaticFiles(directory="docs/images"), name="images")

@app.get("/")
def dashboard():
    if DASHBOARD_HTML.exists():
        return FileResponse(DASHBOARD_HTML)
    return {"message": "AI Supply Chain Optimizer API", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "env": settings.app_env}