import argparse
import json
import math
import re
import subprocess
import time
from pathlib import Path

import httpx
import json


ROOT = Path(__file__).resolve().parents[1]

BASE_URL = "http://127.0.0.1:8080"

REFERENCE_IMAGE = (
    ROOT / "artifacts" / "reference_test" / "sample_image.png"
)

REFERENCE_OUTPUT = json.loads(
    (REFERENCE_IMAGE.parent / "expected_output.json")
    .read_text(encoding="utf-8")
)

EXPECTED_SCORE = REFERENCE_OUTPUT["ai_score"]
EXPECTED_LABEL = REFERENCE_OUTPUT["label"]


COOLDOWN_SECONDS = 30

passed_tests = 0


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def passed(message):
    global passed_tests
    passed_tests += 1
    print(f"PASS: {message}", flush=True)


def check_status(response, expected):
    require(
        response.status_code == expected,
        f"Expected HTTP {expected}, got {response.status_code}"
    )


def check_headers(response):
    expected_headers = {
        "x-content-type-options": "nosniff",
        "x-frame-options": "DENY",
        "referrer-policy": "no-referrer",
        "permissions-policy": (
            "camera=(), microphone=(), geolocation=()"
        )
    }

    for header, expected_value in expected_headers.items():
        require(
            response.headers.get(header) == expected_value,
            f"Missing or incorrect security header: {header}"
        )


def check_csp(response, require_csp):
    enforced = response.headers.get("content-security-policy")

    report_only = response.headers.get(
        "content-security-policy-report-only"
    )

    policy = enforced if require_csp else enforced or report_only

    require(policy, "Content Security Policy header missing")

    directives = {}

    for directive in policy.split(";"):
        parts = directive.split()

        if parts:
            directives[parts[0]] = set(parts[1:])

    expected = {
        "default-src": {"'none'"},
        "script-src": {"'self'"},
        "style-src": {
            "'self'",
            "https://fonts.googleapis.com"
        },
        "font-src": {
            "'self'",
            "https://fonts.gstatic.com"
        },
        "img-src": {"'self'", "blob:"},
        "connect-src": {"'self'"},
        "object-src": {"'none'"},
        "base-uri": {"'none'"},
        "frame-ancestors": {"'none'"},
        "form-action": {"'self'"}
    }

    for directive, sources in expected.items():
        require(
            directives.get(directive) == sources,
            f"Incorrect CSP directive: {directive}"
        )

    return "enforced" if enforced else "report-only"


def check_response(response, status, require_csp):
    check_status(response, status)
    check_headers(response)
    check_csp(response, require_csp)


def predict(client, image_bytes,
            filename="sample_image.png",
            content_type="image/png"):

    return client.post(
        "/api/predict",
        files={
            "file": (filename, image_bytes, content_type)
        }
    )


def check_prediction(response):
    data = response.json()

    require(
        data.get("label") == EXPECTED_LABEL,
        f"Incorrect prediction label: {data}"
    )

    score = data.get("ai_score")

    require(
        type(score) in (int, float),
        f"Invalid score type: {score}"
    )

    require(
        math.isfinite(score) and 0 <= score <= 1,
        f"Invalid AI score: {score}"
    )

    require(
        math.isclose(
            score,
            EXPECTED_SCORE,
            abs_tol=1e-6,
            rel_tol=1e-4
        ),
        f"Reference score mismatch: {score}"
    )

    return score


def cooldown():
    print(
        f"\nCooldown: {COOLDOWN_SECONDS} seconds "
        "for Nginx rate limiter...",
        flush=True
    )

    time.sleep(COOLDOWN_SECONDS)


def verify_backend_port():
    container_id = subprocess.check_output(
        ["docker", "compose", "ps", "-q", "backend"],
        cwd=ROOT,
        text=True,
        timeout=30
    ).strip()

    require(container_id, "Backend container is not running")

    output = subprocess.check_output(
        [
            "docker",
            "inspect",
            container_id,
            "--format",
            "{{json .HostConfig.PortBindings}}"
        ],
        cwd=ROOT,
        text=True,
        timeout=30
    )

    bindings = json.loads(output)

    require(
        not bindings,
        f"Backend has published ports: {bindings}"
    )


def verify(client, require_csp):

    image_bytes = REFERENCE_IMAGE.read_bytes()

    # 1. Frontend availability

    print("\n--- Static Frontend Tests ---")

    response = client.get("/")

    check_response(response, 200, require_csp)

    require(
        "text/html" in response.headers.get("content-type", ""),
        "Incorrect HTML content type"
    )

    require("Drishti" in response.text, "Incorrect frontend page")

    passed("Frontend served successfully - HTTP 200")

    # 2. Discover generated JavaScript and CSS files

    assets = re.findall(
        r'(?:src|href)="(/assets/[^"\s]+\.(?:js|css))"',
        response.text
    )

    require(
        any(path.endswith(".js") for path in assets),
        "JavaScript bundle missing"
    )

    require(
        any(path.endswith(".css") for path in assets),
        "CSS bundle missing"
    )

    for path in assets:
        asset = client.get(path)

        check_response(asset, 200, require_csp)

        content_type = asset.headers.get("content-type", "")

        if path.endswith(".js"):
            require(
                "javascript" in content_type,
                "Incorrect JavaScript MIME type"
            )
        else:
            require(
                "text/css" in content_type,
                "Incorrect CSS MIME type"
            )

        passed(f"Static asset served correctly: {path}")

    # 3. Favicon

    favicon = client.get("/favicon.svg")

    check_response(favicon, 200, require_csp)

    require(
        "image/svg+xml" in favicon.headers.get("content-type", ""),
        "Incorrect favicon MIME type"
    )

    passed("Favicon served successfully")

    # 4. Security headers

    print("\n--- Security Header Tests ---")

    check_headers(response)

    passed("All required security headers are present")

    mode = check_csp(response, require_csp)

    passed(f"Content Security Policy verified ({mode})")

    require(
        response.headers.get("server") == "nginx",
        "Unexpected Server header or version information exposed"
    )

    passed("Nginx version information is hidden")

    # 5. Restricted backend endpoints

    print("\n--- Endpoint Security Tests ---")

    restricted_paths = [
        "/api/health",
        "/api/docs",
        "/api/redoc",
        "/api/openapi.json",
        "/health",
        "/docs",
        "/redoc",
        "/openapi.json"
    ]

    for path in restricted_paths:
        result = client.get(path)

        check_response(result, 404, require_csp)

        passed(f"{path} is not exposed - HTTP 404")

    # 6. HTTP method restriction

    result = client.get("/api/predict")

    check_response(result, 403, require_csp)

    passed("GET /api/predict blocked - HTTP 403")

    # 7. Backend port isolation

    verify_backend_port()

    passed("Backend container has no published host ports")

    # 8. Oversized request rejection

    print("\n--- Upload Security Tests ---")

    oversized_bytes = bytes(12 * 1024 * 1024)

    result = predict(
        client,
        oversized_bytes,
        filename="oversized.bin",
        content_type="application/octet-stream"
    )

    check_response(result, 413, require_csp)

    passed("Oversized 12 MiB upload rejected - HTTP 413")

    # 9. Invalid image rejection

    cooldown()

    result = predict(
        client,
        b"This is not a valid image",
        filename="invalid.png"
    )

    check_response(result, 400, require_csp)

    require(
        isinstance(result.json().get("detail"), str),
        "Backend validation error detail missing"
    )

    passed("Invalid image rejected through Nginx - HTTP 400")

    # 10. Valid reference prediction

    print("\n--- Inference Tests ---")

    result = predict(client, image_bytes)

    check_response(result, 200, require_csp)

    score = check_prediction(result)

    passed(
    f"Reference prediction: {EXPECTED_LABEL}, AI score={score}"
    )

    # 11. Rate limiting

    print("\n--- Rate Limiting Tests ---")

    cooldown()

    statuses = []
    start = time.monotonic()

    for index in range(1, 6):
        result = predict(client, image_bytes)

        status = result.status_code
        statuses.append(status)

        check_headers(result)
        check_csp(result, require_csp)

        print(f"Request {index}: HTTP {status}")

        if status == 200:
            check_prediction(result)
        else:
            require(
                status == 429,
                f"Unexpected response: HTTP {status}"
            )

    elapsed = time.monotonic() - start

    require(
        statuses[:3] == [200, 200, 200],
        f"Expected initial burst to succeed: {statuses}"
    )

    require(
        429 in statuses,
        f"No rate-limit rejection observed: {statuses}. "
        f"Test duration: {elapsed:.2f}s"
    )

    passed(f"Nginx rate limiting verified: {statuses}")

    # 12. Recovery after rate limiting

    cooldown()

    result = predict(client, image_bytes)

    check_response(result, 200, require_csp)

    score = check_prediction(result)

    passed("Server recovered after rate limiting - HTTP 200")

    passed(f"Prediction after recovery: Real, AI score={score}")


def main():

    parser = argparse.ArgumentParser(
        description="Verify Drishti Nginx deployment"
    )

    parser.add_argument(
        "--require-csp",
        action="store_true",
        help="Require enforced Content Security Policy"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("DRISHTI - NGINX INTEGRATION AND SECURITY TESTS")
    print("=" * 60)

    start = time.monotonic()

    try:
        with httpx.Client(
            base_url=BASE_URL,
            timeout=70,
            trust_env=False,
            follow_redirects=False
        ) as client:

            verify(client, args.require_csp)

    except (
        AssertionError,
        OSError,
        ValueError,
        httpx.HTTPError,
        subprocess.SubprocessError
    ) as exc:

        print(f"\nFAIL: {exc}")

        print(
            f"Tests passed before failure: {passed_tests}"
        )

        return 1

    elapsed = time.monotonic() - start

    print("\n" + "=" * 60)
    print("ALL NGINX INTEGRATION AND SECURITY TESTS PASSED")
    print(f"Total checks passed: {passed_tests}")
    print(f"Total execution time: {elapsed:.2f} seconds")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
