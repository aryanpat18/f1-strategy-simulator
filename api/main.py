import logging

from fastapi import FastAPI
from sqlalchemy.exc import SQLAlchemyError

from api.routes.simulation import router as simulation_router
from api.routes.data import router as data_router
from api.routes.post_race import router as post_race_router
from db.database import init_db

logger = logging.getLogger("uvicorn.error")

# ----------------------------
# FastAPI App
# ----------------------------

app = FastAPI(
    title="F1 Strategy Intelligence API",
    version="1.0.0",
)

app.include_router(simulation_router)
app.include_router(data_router)
app.include_router(post_race_router)


@app.on_event("startup")
def startup_event():
    """
    Create database tables if they don't exist (needed for Render deploy).

    A database that is down or expired must not stop the API from starting:
    the simulation endpoints still work from the saved model without it.
    """
    try:
        init_db()
    except SQLAlchemyError:
        logger.exception("Database unavailable at startup; data endpoints will fail.")


@app.get("/health")
def health_check():
    return {"status": "ok"}
