"""AutoSnab Web UI & REST API (Starlette + Uvicorn, zero heavy dependencies)."""
from __future__ import annotations

import argparse
import socket
import threading
import webbrowser
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from src.pipeline import ProcurementPipeline
from src.solver import DEFAULT_TARIFFS


ROOT = Path(__file__).resolve().parent
INDEX_HTML = ROOT / "index.html"

PIPELINE = ProcurementPipeline(
    catalog_path=ROOT / "catalog.json",
    synonyms_path=ROOT / "synonyms.json",
    mode="hybrid",
)


async def homepage(request: Request) -> HTMLResponse:
    return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))


async def api_health(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "mode": PIPELINE.mode,
            "llm_configured": PIPELINE.llm.is_configured,
            "llm_model": PIPELINE.llm.model,
            "catalog_size": len(PIPELINE.catalog),
        }
    )


async def api_query(request: Request) -> JSONResponse:
    body = await request.json()
    text = str(body.get("text", "")).strip()
    req_id = str(body.get("request_id", "WEB-1"))
    if not text:
        return JSONResponse({"error": "Пустой запрос"}, status_code=400)
    res = PIPELINE.process_one(req_id, text)
    return JSONResponse(res.model_dump())


async def api_basket(request: Request) -> JSONResponse:
    body = await request.json()
    text = str(body.get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "Пустая корзина"}, status_code=400)
    res = PIPELINE.process_basket(text, tariffs=DEFAULT_TARIFFS)
    return JSONResponse(res.model_dump())


async def api_batch(request: Request) -> JSONResponse:
    body = await request.json()
    items = body.get("requests")
    if not isinstance(items, list) or not items:
        return JSONResponse({"error": "Ожидается непустой массив requests"}, status_code=400)
    results = PIPELINE.process_batch(items)
    routing: dict[str, int] = {}
    for r in results:
        routing[r.nlu_source] = routing.get(r.nlu_source, 0) + 1
    return JSONResponse(
        {
            "count": len(results),
            "routing": routing,
            "submission": [r.to_submission_dict() for r in results],
            "details": [r.model_dump() for r in results],
        }
    )


app = Starlette(
    routes=[
        Route("/", homepage),
        Route("/api/health", api_health),
        Route("/api/query", api_query, methods=["POST"]),
        Route("/api/basket", api_basket, methods=["POST"]),
        Route("/api/batch", api_batch, methods=["POST"]),
    ]
)


def _find_free_port(start_port: int = 8000, max_tries: int = 20) -> int:
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoSnab Web UI")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    port = _find_free_port(args.port)
    url = f"http://127.0.0.1:{port}"
    print(f"AutoSnab Web UI: {url}")
    if not args.no_browser:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, reload=False)
