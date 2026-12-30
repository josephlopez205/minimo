"""Time POST /predict over HTTP against a local server, one request at a time.

    python -m product.measure_latency http://127.0.0.1:8000
"""
import http.client
import json
import sys
import time
from datetime import date
from urllib.parse import urlparse

import numpy as np

from product.api import D, HERE, VERSION

N = 1000
host = urlparse(sys.argv[1]).netloc
connection = http.client.HTTPConnection(host)
rng = np.random.default_rng(0)
times = []
for i in range(N + 20):                         # the first 20 are a warm-up
    body = json.dumps({"model_version": VERSION, "values": rng.normal(size=D).tolist()})
    start = time.perf_counter()
    connection.request("POST", "/predict", body, {"Content-Type": "application/json"})
    reply = connection.getresponse()
    reply.read()
    assert reply.status == 200
    times.append((time.perf_counter() - start) * 1000)
p50, p95, p99 = np.percentile(times[20:], [50, 95, 99])
out = {"requests": N, "p50_ms": p50, "p95_ms": p95, "p99_ms": p99, "date": date.today().isoformat()}
(HERE / "assets" / "latency.json").write_text(json.dumps(out, indent=1))
print(out)
