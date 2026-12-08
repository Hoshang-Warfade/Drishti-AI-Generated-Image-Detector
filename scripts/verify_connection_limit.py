import socket
import time

import httpx


HOST = "127.0.0.1"
PORT = 8080
BASE_URL = f"http://{HOST}:{PORT}"


def open_pending_request():
    connection = socket.create_connection(
        (HOST, PORT), timeout=5
    )

    request = (
        "POST /api/predict HTTP/1.1\r\n"
        f"Host: {HOST}:{PORT}\r\n"
        "Content-Type: application/octet-stream\r\n"
        "Content-Length: 1024\r\n"
        "Connection: close\r\n"
        "\r\n"
        "a"
    )

    connection.sendall(request.encode())

    return connection


def main():
    connections = []

    print("Waiting for rate limiter cooldown...")
    time.sleep(30)

    try:
        connections.append(open_pending_request())
        connections.append(open_pending_request())

        time.sleep(1)

        print("Opened two pending requests")

        response = httpx.post(
            f"{BASE_URL}/api/predict",
            files={
                "file": (
                    "invalid.png",
                    b"invalid image",
                    "image/png"
                )
            },
            timeout=10
        )

        assert response.status_code == 429, (
            f"Expected 429, got {response.status_code}"
        )

        print("PASS: Third concurrent request rejected - HTTP 429")

    finally:
        for connection in connections:
            connection.close()

        print("All test connections closed")

    print("Waiting for rate limiter cooldown...")
    time.sleep(30)

    response = httpx.post(
        f"{BASE_URL}/api/predict",
        files={
            "file": (
                "invalid.png",
                b"invalid image",
                "image/png"
            )
        },
        timeout=10
    )

    assert response.status_code == 400, (
        f"Expected 400, got {response.status_code}"
    )

    print("PASS: Request accepted after connections released")
    print("ALL CONNECTION LIMIT TESTS PASSED")


if __name__ == "__main__":
    main()