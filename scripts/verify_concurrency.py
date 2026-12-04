from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from pathlib import Path
import json
import numpy as np

from fastapi.testclient import TestClient
from backend.app.main import app


REFERENCE_DIR = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "reference_test"
)

image_bytes = (REFERENCE_DIR / "sample_image.png").read_bytes()

expected = json.loads(
    (REFERENCE_DIR / "expected_output.json").read_text()
)

NUM_REQUESTS = 5


def send_request(client, request_id):

    start = perf_counter()

    response = client.post(
        "/predict",
        files={
            "file": ("sample_image.png", image_bytes, "image/png")
        }
    )

    elapsed = perf_counter() - start

    assert response.status_code == 200

    result = response.json()

    assert result["label"] == expected["label"]

    assert np.isclose(
        result["ai_score"],
        expected["ai_score"],
        atol=1e-6,
        rtol=1e-4
    )

    print(f"Request {request_id}: PASSED ({elapsed:.4f}s)")


with TestClient(app) as client:

    print("\nWarm-up request:")
    send_request(client, 0)

    print("\nSequential testing:")

    start = perf_counter()

    for i in range(1, NUM_REQUESTS + 1):
        send_request(client, i)

    sequential_time = perf_counter() - start

    print("\nConcurrent testing:")

    start = perf_counter()

    with ThreadPoolExecutor(max_workers=NUM_REQUESTS) as executor:

        futures = []

        for i in range(1, NUM_REQUESTS + 1):
            future = executor.submit(send_request, client, i)
            futures.append(future)

        for future in futures:
            future.result()

    concurrent_time = perf_counter() - start

    print(f"\nSequential time: {sequential_time:.4f}s")
    print(f"Concurrent time: {concurrent_time:.4f}s")

    print("\nAll concurrency tests passed.")


    