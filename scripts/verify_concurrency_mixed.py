from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from pathlib import Path
import sys
import numpy as np

from fastapi.testclient import TestClient
from backend.app.main import app


REFERENCE_DIR = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "reference_test"
)

if len(sys.argv) != 3:
    raise ValueError("Provide paths to two additional images.")

image_paths = [
    REFERENCE_DIR / "sample_image.png",
    Path(sys.argv[1]),
    Path(sys.argv[2])
]

images = [
    (path.name, path.read_bytes())
    for path in image_paths
]

REQUESTS = [0, 1, 2, 1, 0]

barrier = Barrier(len(REQUESTS))


def get_prediction(client, image_index):

    filename, image_bytes = images[image_index]

    response = client.post(
        "/predict",
        files={
            "file": (filename, image_bytes)
        }
    )

    assert response.status_code == 200, response.text

    return response.json()


def verify_request(client, request_id, image_index, baselines):

    barrier.wait(timeout=30)

    result = get_prediction(client, image_index)

    expected = baselines[image_index]

    assert result["label"] == expected["label"]

    assert np.isclose(
        result["ai_score"],
        expected["ai_score"],
        atol=1e-6,
        rtol=1e-4
    )

    print(
        f"Request {request_id}: "
        f"{images[image_index][0]} - PASSED"
    )


with TestClient(app) as client:

    baselines = {}

    print("\nGenerating sequential baselines:")

    for i in range(len(images)):

        baselines[i] = get_prediction(client, i)

        print(images[i][0], baselines[i])

    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            assert not np.isclose(
                baselines[i]["ai_score"],
                baselines[j]["ai_score"],
                atol=1e-6,
                rtol=1e-4
            ), "Choose images with distinct prediction scores."

    print("\nMixed-image concurrent testing:")

    with ThreadPoolExecutor(
        max_workers=len(REQUESTS)
    ) as executor:

        futures = []

        for request_id, image_index in enumerate(REQUESTS, start=1):

            future = executor.submit(
                verify_request,
                client,
                request_id,
                image_index,
                baselines
            )

            futures.append(future)

        for future in futures:
            future.result()

    print("\nAll mixed-image concurrency tests passed.")