import argparse
import hashlib
import io
import json
import math
import re
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[1]

LOCK = ROOT / "deploy" / "model-release.json"

REPO = (
    "https://github.com/Hoshang-Warfade/"
    "Drishti-AI-Generated-Image-Detector"
)

FILES = (
    "artifacts/experiment_d_best.keras",
    "artifacts/clip_converter_config.json",
    "artifacts/inference_config.json",
    "artifacts/preprocessing_reference.py",
    "artifacts/training_reference.json",
    "artifacts/environment_versions.json",
    "artifacts/requirements.txt",
    "artifacts/reference_test/sample_image.png",
    "artifacts/reference_test/expected_embedding.npy",
    "artifacts/reference_test/expected_output.json",
)

MAX_BYTES = 20 * 1024 * 1024

MODEL_V1 = (
    "6cc199ef925793e8d00d5bfeb92bea0741"
    "cc44a8b43a36f9bf743ee731d9f78e"
)

IMAGE_V1 = (
    "62a3af077882064aaffba0692c005ee33c"
    "f74a5737e4f80692929d5943f17d0b"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_files(files, lock):
    training = json.loads(
        files["artifacts/training_reference.json"]
    )

    config = json.loads(
        files["artifacts/inference_config.json"]
    )

    expected = json.loads(
        files["artifacts/reference_test/expected_output.json"]
    )

    model_hash = sha(
        files["artifacts/experiment_d_best.keras"]
    )

    image_hash = sha(
        files["artifacts/reference_test/sample_image.png"]
    )

    if (
        model_hash != training["model_sha256"]
        or model_hash != lock["model_sha256"]
    ):
        raise ValueError("Model checksum mismatch")

    if (
        image_hash != expected["sha256"]
        or image_hash != lock["reference_sha256"]
    ):
        raise ValueError("Reference image checksum mismatch")

    if expected["image"] != "sample_image.png":
        raise ValueError("Unexpected reference image filename")

    if not (
        config["pipeline_id"]
        == training["pipeline_id"]
        == expected["pipeline_id"]
    ):
        raise ValueError("Pipeline configuration mismatch")

    score = expected["ai_score"]

    if (
        type(score) not in (int, float)
        or not math.isfinite(score)
        or not 0 <= score <= 1
    ):
        raise ValueError("Invalid reference score")

    expected_label = config["labels"][
        str(int(score >= config["threshold"]))
    ]

    if expected["label"] != expected_label:
        raise ValueError("Reference label/threshold mismatch")

    print("PASS: Model, reference image and pipeline verified")


def package(tag):
    if not re.fullmatch(r"model-v\d+\.\d+\.\d+", tag):
        raise ValueError("Expected tag model-vX.Y.Z")

    files = {
        name: (ROOT / name).read_bytes()
        for name in FILES
    }

    lock = {
        "tag": tag,
        "asset": f"drishti-{tag}.zip",
        "model_sha256": sha(files[FILES[0]]),
        "reference_sha256": sha(files[FILES[7]]),
    }

    if tag == "model-v1.0.0" and (
        lock["model_sha256"] != MODEL_V1
        or lock["reference_sha256"] != IMAGE_V1
    ):
        raise ValueError(
            "Original v1 model or reference changed. "
            "Use a new version for intentional changes."
        )

    verify_files(files, lock)

    destination = (
        Path(tempfile.gettempdir()) / "drishti-model-release"
    )

    destination.mkdir(exist_ok=True)

    archive = destination / lock["asset"]

    buffer = io.BytesIO()

    with ZipFile(buffer, "w") as z:
        for name, data in files.items():
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED

            z.writestr(entry, data)

            print(f"PACKAGED: {name}")

    archive_bytes = buffer.getvalue()

    with ZipFile(io.BytesIO(archive_bytes)) as z:
        if z.testzip() is not None:
            raise ValueError("ZIP integrity check failed")

    lock["sha256"] = sha(archive_bytes)

    if LOCK.exists():
        existing = json.loads(
            LOCK.read_text(encoding="utf-8")
        )

        if existing != lock:
            raise ValueError(
                "Existing release manifest differs. "
                "Do not overwrite an existing model version."
            )

    archive.write_bytes(archive_bytes)

    LOCK.parent.mkdir(exist_ok=True)

    LOCK.write_text(
        json.dumps(lock, indent=2) + "\n",
        encoding="utf-8",
    )

    checksum_file = destination / "SHA256SUMS"

    checksum_file.write_text(
        f"{lock['sha256']}  {archive.name}\n",
        encoding="ascii",
    )

    print("PASS: ZIP integrity verified")
    print(f"Archive: {archive}")
    print(f"Manifest: {LOCK}")
    print(f"SHA-256: {lock['sha256']}")
    print("Package prepared locally; no files published.")


def fetch():
    lock = json.loads(
        LOCK.read_text(encoding="utf-8")
    )

    tag = lock["tag"]
    asset = lock["asset"]

    if (
        not re.fullmatch(r"model-v\d+\.\d+\.\d+", tag)
        or asset != f"drishti-{tag}.zip"
    ):
        raise ValueError("Invalid release name")

    url = f"{REPO}/releases/download/{tag}/{asset}"

    print(f"Downloading model release: {tag}")

    with urlopen(url, timeout=90) as response:
        archive = response.read(MAX_BYTES + 1)

    if len(archive) > MAX_BYTES:
        raise ValueError("Archive exceeds size limit")

    if sha(archive) != lock["sha256"]:
        raise ValueError("Archive checksum mismatch")

    print("PASS: Archive checksum verified")

    with ZipFile(io.BytesIO(archive)) as z:
        entries = z.infolist()

        if (
            len(entries) != len(FILES)
            or set(z.namelist()) != set(FILES)
        ):
            raise ValueError("Unexpected archive entries")

        if sum(info.file_size for info in entries) > MAX_BYTES:
            raise ValueError("Archive expands beyond limit")

        files = {
            name: z.read(name)
            for name in FILES
        }

    verify_files(files, lock)

    for name, data in files.items():
        target = ROOT / name

        if target.exists() and target.read_bytes() != data:
            raise ValueError(
                f"Refusing to overwrite existing file: {name}"
            )

    for name, data in files.items():
        target = ROOT / name

        target.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        target.write_bytes(data)

    print("PASS: Model release downloaded and extracted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    sub = parser.add_subparsers(
        dest="command",
        required=True,
    )

    p = sub.add_parser("package")

    p.add_argument(
        "--tag",
        default="model-v1.0.0",
    )

    sub.add_parser("fetch")

    args = parser.parse_args()

    if args.command == "package":
        package(args.tag)
    else:
        fetch()