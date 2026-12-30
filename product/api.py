"""Minimo: prediction API and web pages in one process.

    uvicorn product.api:app --port 8000
"""
import html
import json
import math
import os
from pathlib import Path

import markdown
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

HERE = Path(__file__).resolve().parent
WEB = HERE / "web"
MAX_WINDOWS = 1000
MAX_BODY = 4_000_000          # bytes; Vercel refuses request bodies a little above this

with np.load(HERE / "assets" / "classifier.npz") as f:      # plain arrays, no pickles
    COEF, INTERCEPT = f["coef"], f["intercept"]
    LABELS, VERSION = f["labels"].tolist(), str(f["version"])
D = COEF.shape[1]


def classify(Z):
    """Multinomial logistic regression: softmax of a linear score."""
    s = Z @ COEF.T + INTERCEPT
    s = np.exp(s - s.max(axis=1, keepdims=True))
    p = s / s.sum(axis=1, keepdims=True)
    best = p.argmax(axis=1)
    return [{"activity": LABELS[k], "confidence": round(float(p[i, k]), 4)} for i, k in enumerate(best)]


class Window(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", protected_namespaces=(),
                              json_schema_extra={"example": {"model_version": VERSION, "values": [0.0] * D}})
    model_version: str
    values: list[float] = Field(description=f"Exactly {D} numbers from the encoder")


class Batch(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", protected_namespaces=())
    model_version: str
    windows: list[list[float]] = Field(description=f"1 to {MAX_WINDOWS} windows of {D} numbers")


class Prediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    activity: str
    confidence: float
    model_version: str


app = FastAPI(title="Minimo API", version=VERSION, redoc_url=None,
              description="Recognizes an activity from a compressed window of motion features.")
app.add_middleware(GZipMiddleware, minimum_size=2000, compresslevel=5)


@app.middleware("http")
async def guard(request: Request, call_next):
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if not size.isdigit():
            return JSONResponse({"error": "A Content-Length header is required."}, 411)
        if int(size) > MAX_BODY:
            return JSONResponse({"error": f"Request is larger than {MAX_BODY:,} bytes."}, 413)
    response = await call_next(request)
    docs = request.url.path == "/docs"           # Swagger UI loads its files from a CDN
    cdn = " https://cdn.jsdelivr.net 'unsafe-inline'" if docs else ""
    response.headers.update({
        "Content-Security-Policy": f"default-src 'self'; script-src 'self'{cdn}; "
                                   f"style-src 'self' 'unsafe-inline'{' https://cdn.jsdelivr.net' if docs else ''}; "
                                   "img-src 'self' data: https://fastapi.tiangolo.com; object-src 'none'; "
                                   "base-uri 'none'; frame-ancestors 'none'",
        "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"})
    if request.url.path.startswith("/static/"):
        immutable = "/vendor/" in request.url.path
        response.headers["Cache-Control"] = f"public, max-age={31536000 if immutable else 3600}"
    return response


@app.exception_handler(RequestValidationError)
async def invalid(_, exc):
    """One readable sentence. The input is not echoed, since it may hold personal data."""
    e = exc.errors()[0]
    where = ".".join(str(p) for p in e["loc"] if p != "body") or "body"
    return JSONResponse({"error": f"{where}: {e['msg']}"}, 422)


@app.exception_handler(HTTPException)
async def failed(_, exc):
    return JSONResponse({"error": exc.detail}, exc.status_code)


def check(version, windows, name):
    if version != VERSION:
        raise HTTPException(422, f"Unknown model_version. This server runs {VERSION}.")
    for i, w in enumerate(windows):
        label = name if name == "values" else f"{name}.{i}"
        if len(w) != D:
            raise HTTPException(422, f"{label}: expected {D} numbers, got {len(w)}.")
        for j, v in enumerate(w):
            if not math.isfinite(v):
                raise HTTPException(422, f"{label}.{j}: missing or infinite value.")


@app.get("/health", tags=["service"])
def health():
    return {"status": "ok", "model_version": VERSION, "d": D}


@app.post("/predict", tags=["prediction"], response_model=Prediction)
def predict(body: Window):
    """Classify one window."""
    check(body.model_version, [body.values], "values")
    return {**classify(np.array([body.values]))[0], "model_version": VERSION}


@app.post("/predict/batch", tags=["prediction"])
def predict_batch(body: Batch):
    """Classify up to 1,000 windows in one request."""
    if not 1 <= len(body.windows) <= MAX_WINDOWS:
        raise HTTPException(422, f"windows: send between 1 and {MAX_WINDOWS}, got {len(body.windows)}.")
    check(body.model_version, body.windows, "windows")
    return {"model_version": VERSION, "predictions": classify(np.array(body.windows))}


SITE = json.loads((WEB / "data" / "site.json").read_text())


def volunteer_table():
    small, full = SITE["final"]["f1_per_volunteer"], SITE["full"]["f1_per_volunteer"]
    rows = [f"| {k} | {v:.3f} | {full[k]:.3f} |" for k, v in sorted(small.items(), key=lambda q: q[1])]
    return "\n".join(["| Volunteer | 60 values | 561 features |", "|---|---|---|", *rows])


def document(name, title):
    source = (HERE / f"{name}.md").read_text(encoding="utf8")
    p95 = f"{SITE['latency']['p95_ms']:.1f}" if SITE["latency"] else "not measured"
    source = source.replace("{{p95}}", p95).replace("{{volunteers}}", volunteer_table())
    text = markdown.markdown(source, extensions=["tables"])
    page = (WEB / "document.html").read_text(encoding="utf8")
    return page.replace("{{title}}", html.escape(title)).replace("{{body}}", text)


DOCUMENTS = {"business-case": document("business-case", "Business case"),
             "model-card": document("model-card", "Model card")}


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def home():
    return FileResponse(WEB / "index.html")


@app.api_route("/{page}", methods=["GET", "HEAD"], include_in_schema=False)
def page(page: str):
    if page in DOCUMENTS:
        return HTMLResponse(DOCUMENTS[page])
    if page in ("demo", "dashboard"):
        return FileResponse(WEB / f"{page}.html")
    raise HTTPException(404, "Page not found.")


app.mount("/static", StaticFiles(directory=WEB), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 80)))
