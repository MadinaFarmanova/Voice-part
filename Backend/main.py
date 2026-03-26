from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from Backend.api.routes import insights
from Backend.api.routes import interaction
from Backend.jobs.scheduler import start_scheduler, stop_scheduler


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    start_scheduler()
    yield
    # Shutdown
    stop_scheduler()


app = FastAPI(
    title="Voice Analysis API",
    description="API for accessing voice analysis insights and trends for the dashboard",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS for Dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
# IMPORTANT: your insights router file should NOT also prefix "/api/voice"
app.include_router(insights.router, prefix="/api/voice", tags=["Voice Insights"])
app.include_router(interaction.router, prefix="/api/interaction", tags=["Interaction"])


@app.get("/")
async def root():
    return {"message": "Voice Analysis API is running. Check /docs for endpoints."}


@app.get("/health")
async def health():
    return {"status": "ok"}