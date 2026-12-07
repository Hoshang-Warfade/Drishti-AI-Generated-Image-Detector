import argparse
import io
import math
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import json
import httpx
from PIL import Image


API_URL = "http://localhost:5173/api"

REFERENCE_OUTPUT = json.loads(
    (
        Path(__file__).resolve().parents[1]
        / "artifacts"
        / "reference_test"
        / "expected_output.json"
    ).read_text(encoding="utf-8")
)

EXPECTED_SCORE = REFERENCE_OUTPUT["ai_score"]
EXPECTED_LABEL = REFERENCE_OUTPUT["label"]

CONCURRENT_REQUESTS = 10
REQUEST_TIMEOUT = 60


def predict(content, filename="sample.png"):
    return httpx.post(
        f"{API_URL}/predict",
        files={
            "file": (filename, content, "image/png")
        },
        timeout=REQUEST_TIMEOUT
    )


def verify_reference(content):
    response = predict(content)

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["label"] == EXPECTED_LABEL

    assert math.isclose(
        result["ai_score"],
        EXPECTED_SCORE,
        rel_tol=0,
        abs_tol=1e-6
    ), result

    print("PASS: Reference prediction")
    print(result)


def verify_invalid_images():
    corrupted = b"This is not a valid image"

    response = predict(corrupted)

    assert response.status_code == 400, response.text

    print("PASS: Corrupted image rejected")
    print(response.text)

    buffer = io.BytesIO()

    frame1 = Image.new("RGB", (100, 100), "red")
    frame2 = Image.new("RGB", (100, 100), "green")

    frame1.save(
        buffer,
        format="PNG",
        save_all=True,
        append_images=[frame2],
        duration=100,
        loop=0
    )

    response = predict(
        buffer.getvalue(),
        "animated.png"
    )

    assert response.status_code == 400, response.text

    print("PASS: Animated image rejected")
    print(response.text)

    buffer = io.BytesIO()

    with Image.new("RGB", (6000, 5000)) as image:
        image.save(buffer, format="PNG")

    response = predict(
        buffer.getvalue(),
        "large_resolution.png"
    )

    assert response.status_code == 400, response.text

    print("PASS: Excessive resolution rejected")
    print(response.text)


def verify_concurrency(content):
    barrier = threading.Barrier(
        CONCURRENT_REQUESTS
    )

    def send_request():
        barrier.wait(timeout=30)
        return predict(content)

    with ThreadPoolExecutor(
        max_workers=CONCURRENT_REQUESTS
    ) as executor:

        futures = [
            executor.submit(send_request)
            for _ in range(CONCURRENT_REQUESTS)
        ]

        responses = [
            future.result()
            for future in futures
        ]

    counts = Counter(
        response.status_code
        for response in responses
    )

    print("Concurrent request results:", dict(counts))

    assert all(
        response.status_code in (200, 503)
        for response in responses
    ), dict(counts)

    assert counts[200] > 0

    for response in responses:
        if response.status_code == 503:
            print("Overload response:", response.text)
            break

    if counts[503] > 0:
        print("PASS: Admission control rejection observed")
    else:
        print("INCONCLUSIVE: Admission limit was not reached")

    response = predict(content)

    assert response.status_code == 200, response.text

    print("PASS: Server recovered after concurrent requests")

    return counts[503] > 0


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "reference_image",
        type=Path
    )

    args = parser.parse_args()

    content = args.reference_image.read_bytes()

    verify_reference(content)

    verify_invalid_images()

    overload_verified = verify_concurrency(content)

    if overload_verified:
        print("\nAll integration checks passed.")
    else:
        print("\nAll other checks passed.")
        print("Admission control requires another verification.")


if __name__ == "__main__":
    main()