from contextlib import asynccontextmanager
import logging
import threading

from fastapi import FastAPI

from app.poller import run_forever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    stop_event = threading.Event()
    thread = threading.Thread(
        target=run_forever,
        args=(stop_event,),
        name="gmail-poller",
        daemon=True,
    )
    thread.start()
    try:
        yield
    finally:
        stop_event.set()
        thread.join(timeout=5)


app = FastAPI(title="AI customer support", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}