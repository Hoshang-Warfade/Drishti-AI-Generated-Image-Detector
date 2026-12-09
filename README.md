<h1 align="center">Drishti</h1>

<p align="center">
  <strong>AI-Generated Image Detector</strong>
</p>

<p align="center">
  An end-to-end machine learning application for distinguishing real images from AI-generated images using pretrained visual representations.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB" alt="React">
  <img src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/AWS-EC2-FF9900?logo=amazonwebservices&logoColor=white" alt="AWS EC2">
</p>

<p align="center">
  <a href="https://github.com/Hoshang-Warfade/Drishti-AI-Generated-Image-Detector/actions/workflows/ci.yml">
    <img src="https://github.com/Hoshang-Warfade/Drishti-AI-Generated-Image-Detector/actions/workflows/ci.yml/badge.svg?branch=main" alt="Continuous Integration">
  </a>
  <img src="https://img.shields.io/badge/Model-Experiment%20D-24543D" alt="Experiment D">
  <img src="https://img.shields.io/badge/Project-Educational-24543D" alt="Educational project">
</p>

---

## Overview

With recent advances in image-generation models, distinguishing real photographs from AI-generated images has become increasingly difficult.

I developed Drishti to explore this problem through machine learning and build an accessible application around the trained detector.

The project started with experiments using EfficientNetB0 and CLIP, followed by dataset bias investigation, robustness testing, ablation studies and cross-generator evaluation.

The final model combines a frozen CLIP ViT-B/32 image encoder with an MLP classifier trained on images from both older and modern image generators.

The classifier is integrated into a FastAPI backend and a responsive React frontend, containerized using Docker and deployed on AWS EC2.

## Live Demo

**Website:** [Drishti — AI-Generated Image Detector](https://drishti-ai-image-detector.duckdns.org)

The application is configured to operate daily from **9:00 AM to 1:00 AM IST the following day**.

Overnight downtime is scheduled to reduce cloud resource usage. The application may take a short time to become available after server startup.

Drishti is a non-commercial educational project. Its predictions are experimental and should not be treated as definitive proof of image authenticity.

## Application Preview

### Image Analysis Workspace

![Drishti Homepage](docs/images/application-homepage.png)

### How It Works

![Drishti Application Overview](docs/images/application-overview.png)

### Prediction Result

![Drishti Prediction Result](docs/images/application-result.png)



## Key Features

### Machine Learning

- Frozen CLIP ViT-B/32 image encoder with a trained MLP classifier.
- Mixed-distribution training using 11,700 images.
- Evaluation across older and modern image generators.
- Consistent image preprocessing during training and inference.
- Versioned model artifacts and reference inference verification.

### Web Application

- Responsive and easy-to-use image analysis interface.
- File selection and drag-and-drop upload.
- Local image preview, replacement and removal.
- Support for JPEG, PNG and static WebP images.
- Real or AI-generated classification with an AI score.
- Input validation, loading feedback and error handling.

### Backend and Deployment

- REST API developed using FastAPI.
- Shared inference engine with concurrency and admission control.
- Docker-based deployment with a persistent CLIP cache.
- Nginx reverse proxy with HTTPS and request protection.
- Automated verification through GitHub Actions.
- Automatic DNS updates, certificate renewal and scheduled server operation.

## System Architecture

![Drishti System Architecture](docs/images/system-architecture.png)

The React frontend submits images to the prediction API through Nginx.

FastAPI validates the uploaded image, executes the CLIP and MLP inference pipeline, and returns a JSON response containing the predicted label and AI score.

The frontend processes this response and displays the result to the user.

The backend runs within a private Docker network and is not directly exposed to the internet.

For more details, see [Application Architecture](docs/application.md) and [Deployment](docs/deployment.md).

## Model Development

The final model was selected after a series of experiments rather than relying on a single training result.

| Stage | Objective |
|---|---|
| A, B and C | Compare EfficientNetB0 and CLIP-based classifiers |
| A2, B2 and C2 | Investigate preprocessing and compression robustness |
| C3 | Improve cross-generator detection using a multi-generator CLIP + MLP model |
| C4, C5 and C6 | Study classifier architecture, dataset size and generator diversity |
| Improved C3 | Improve detection of modern AI-generated images |
| Experiment D | Combine older and modern training distributions |

Experiment D was selected because it provided the best overall balance across the evaluated image distributions.

The complete research journey, including the initial experiments and ablation study, is available in [Model Experiments](docs/experiments.md).

### Research Journey

The complete machine learning research journey, including dataset
preparation, experimental methodology, pseudocode, comparative results,
failure analysis and final model selection, is documented on Kaggle.

[Explore the Drishti Research Journey on Kaggle](https://www.kaggle.com/code/hoshangwarfade/drishti-ai-image-detection-research-journey)

### Final Model

| Property | Configuration |
|---|---|
| Feature extractor | Frozen CLIP ViT-B/32 |
| Input resolution | 224 x 224 |
| Embedding size | 512 |
| Classifier | Multilayer Perceptron |
| Training images | 11,700 |
| Validation images | 1,600 |
| Training strategy | Domain and class-balanced sample weighting |
| Output | Binary classification score |
| Decision threshold | 0.5 |
| Model version | `model-v1.0.0` |

Only the MLP classifier was trained. The pretrained CLIP backbone remained frozen.

Detailed architecture, training configuration and model selection results are available in [Model Training and Evaluation](docs/training.md).

## Evaluation Results

The final Experiment D classifier was compared with Original C3 and Improved C3 using consistent JPEG-Q90 preprocessing and a classification threshold of 0.5.

### Benchmark Accuracy

| Evaluation dataset | Original C3 | Improved C3 | Experiment D |
|---|---:|---:|---:|
| GenImage 8K | 77.88% | 58.54% | **90.66%** |
| AI Detector Arena v0.1 | 48.82% | 69.77% | **72.42%** |
| FLUX OOD | 57.67% | 84.67% | **86.33%** |
| Gemini | 32.67% | **90.33%** | 82.67% |

Experiment D achieved the highest accuracy on three of the four evaluated benchmarks.

### Real-World Pilot

A separate collection of 30 images, containing 15 real photographs and 15 AI-generated images, was used for an additional practical comparison.

| Metric | Original C3 | Improved C3 | Experiment D |
|---|---:|---:|---:|
| Accuracy | 63.33% | 53.33% | **73.33%** |
| AI recall | 26.67% | 53.33% | **80.00%** |
| Macro F1 | 57.64% | 53.33% | **73.21%** |
| Correct predictions | 19/30 | 16/30 | **22/30** |

The historical benchmarks were examined during model development, so these results are retrospective comparisons.

The 30-image pilot provides additional practical evidence but is too small to establish general real-world accuracy.

Experiment D still produces false positives, particularly on unfamiliar real-image distributions. Complete metrics and evaluation conditions are available in [training.md](docs/training.md).

## Technology Stack

| Area | Technologies |
|---|---|
| Machine Learning | TensorFlow, Keras, KerasHub, CLIP, scikit-learn |
| Image Processing | Pillow, NumPy |
| Backend | Python, FastAPI, Uvicorn, Pydantic |
| Frontend | React, Vite, JavaScript, CSS |
| Containerization | Docker, Docker Compose |
| Web Server | Nginx |
| Continuous Integration | GitHub Actions |
| Cloud Infrastructure | AWS EC2, EBS, IAM, EventBridge Scheduler |
| DNS and HTTPS | DuckDNS, Let's Encrypt, Certbot |
| Model Development | Kaggle |

## Quick Start

The application can be run locally using Docker Compose without manually setting up separate frontend and backend environments.

### Prerequisites

- Git
- Python 3.13
- Docker Engine or Docker Desktop
- Docker Compose
- Internet access for the initial dependency and model downloads
- Authorized access to the model artifacts

The Docker configuration has been tested using Linux-based containers on an x86-64 CPU environment.

### 1. Clone the Repository

```bash
git clone https://github.com/Hoshang-Warfade/Drishti-AI-Generated-Image-Detector.git
cd Drishti-AI-Generated-Image-Detector
```

### 2. Prepare the Model Artifacts

Review the dataset usage conditions and model distribution considerations in [dataset.md](docs/dataset.md) before obtaining or using the model.

For authorized use, the model retrieval utility is:

```bash
python -m scripts.model_release fetch
```

The utility verifies the expected archive and artifact checksums before extracting the model bundle into the `artifacts/` directory.

On Linux, use `python3` if the `python` command is unavailable.

### 3. Build the Docker Images

```bash
docker compose build
```

### 4. Initialize the CLIP Cache

Create the persistent cache volume:

```bash
docker volume create drishti-clip-cache
```

Set the volume ownership for the backend's non-root user:

```bash
docker run --rm --user 0 --mount type=volume,source=drishti-clip-cache,target=/home/drishti/.cache drishti-backend:v2 chown 10001:10001 /home/drishti/.cache
```

This initialization is required only when setting up a new cache volume.

### 5. Start the Application

```bash
docker compose up -d --no-build --wait --wait-timeout 360
```

Check the container status:

```bash
docker compose ps
```

Open the application in your browser:

**http://127.0.0.1:8080**

The first startup may take longer because the pretrained CLIP weights need to be downloaded.

Subsequent startups reuse the persistent cache.

### 6. Stop the Application

```bash
docker compose down
```

The local model artifacts and external CLIP cache volume are retained.

For development without Docker, see [Local Development Setup](docs/application.md#13-running-the-application-locally).

For detailed Docker configuration, production HTTPS setup and cloud infrastructure, see [Deployment](docs/deployment.md).

## API

The application exposes a prediction endpoint through Nginx.

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/predict` | Analyze an uploaded image |

The endpoint accepts a multipart form request containing an image in the `file` field.

### Example Request

With the local Docker application running:

```bash
curl -X POST -F "file=@artifacts/reference_test/sample_image.png" http://127.0.0.1:8080/api/predict
```

On Windows PowerShell, use `curl.exe` if `curl` resolves to a PowerShell alias.

### Example Response

```json
{
  "label": "Real",
  "ai_score": 0.0008172281668521464
}
```

The classification threshold is 0.5.

- Below 0.5: Real
- Greater than or equal to 0.5: AI-generated

The AI score is the sigmoid output of the classifier and is not a calibrated probability of image authenticity.

### Input Requirements

| Property | Requirement |
|---|---|
| Supported formats | JPEG, PNG and static WebP |
| Maximum file size | 10 MiB |
| Maximum image resolution | 25 megapixels |
| Animated images | Not supported |

Further API details and response codes are documented in [application.md](docs/application.md).

## Testing and Verification

The application was tested incrementally during development, from individual model components to the deployed HTTPS application.

Verification includes:

- Reference inference and embedding consistency.
- Image and numerical validation.
- API integration and error handling.
- Concurrent predictions and overload recovery.
- Frontend interaction and API integration.
- Docker networking and Nginx request protection.
- Production HTTPS and deployment recovery.

### Inference Reproducibility

The saved reference image produced consistent results across different environments.

| Environment | AI score |
|---|---:|
| Kaggle | 0.0008172406814992428 |
| Local CPU | 0.0008172309026122093 |
| Docker | 0.0008172281668521464 |
| AWS EC2 | 0.0008172281668521464 |

All four environments returned the expected `Real` label, with scores within the defined numerical tolerance.

### Concurrency Investigation

During a local five-request experiment, introducing an inference lock reduced average concurrent request latency from 0.7668 seconds to 0.5100 seconds.

This represents an improvement of approximately 33.5%, with a small reduction in aggregate throughput.

The complete test conditions and performance trade-offs are documented in [application.md](docs/application.md).

### Continuous Integration

GitHub Actions runs four verification jobs:

- Backend and ML checks.
- Frontend checks.
- Repository security checks.
- Docker and Nginx integration.

The workflow runs on pull requests, pushes to the main branch and manual execution.

Deployment to AWS remains manual.

[View GitHub Actions workflow runs](https://github.com/Hoshang-Warfade/Drishti-AI-Generated-Image-Detector/actions)

## Repository Structure

```text
Drishti-AI-Generated-Image-Detector/
├── .github/
│   └── workflows/
│       └── ci.yml
├── backend/
│   ├── app/
│   └── Dockerfile
├── frontend/
│   ├── public/
│   ├── src/
│   └── Dockerfile
├── deploy/
│   ├── host/
│   ├── nginx/
│   └── model-release.json
├── docs/
│   ├── images/
│   ├── experiments.md
│   ├── dataset.md
│   ├── training.md
│   ├── local_inference.md
│   ├── application.md
│   ├── decisions.md
│   └── deployment.md
├── scripts/
├── compose.yaml
├── compose.https.yaml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

The model artifacts are stored separately in the local `artifacts/` directory after retrieval and are not tracked directly in Git.

## Documentation

| Document | Description |
|---|---|
| [Model Experiments](docs/experiments.md) | Initial experiments, robustness investigation and ablation study |
| [Dataset Preparation](docs/dataset.md) | Dataset sources, sampling, overlap checks and attribution |
| [Model Training and Evaluation](docs/training.md) | Final model architecture, training and evaluation results |
| [Local Inference](docs/local_inference.md) | Model export, reproducibility and reference verification |
| [Application Architecture](docs/application.md) | Frontend, backend, API, concurrency and testing |
| [Technical Decisions](docs/decisions.md) | Reasoning behind the main technical choices |
| [Deployment](docs/deployment.md) | Docker, CI, AWS infrastructure, HTTPS and automation |

## Limitations and Future Work

AI-generated image detection remains a challenging problem because image-generation models and real-image distributions continue to evolve.

The current detector:

- May misclassify both real and generated images.
- Can perform differently across image generators and image sources.
- Returns an uncalibrated classification score.
- Has limited independent real-world evaluation.

Possible future improvements include broader training data, larger independent evaluation datasets, score calibration and uncertainty-aware classification.

Drishti should be used as an additional indication of possible AI generation rather than definitive evidence about an image's origin.

## Dataset Acknowledgements

This project builds upon existing datasets, pretrained models and research contributions.

| Resource | Contribution |
|---|---|
| [GenImage](https://github.com/GenImage-Dataset/GenImage) | Real and generated images for training and evaluation |
| [TerraVis](https://huggingface.co/datasets/ShyFoo/TerraVis-Annotations) | Modern AI-generated images |
| [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) | Additional real-image samples |
| [AI Detector Arena](https://github.com/AI-Detect-Arena/benchmark-dataset) | Additional benchmark evaluation |
| [OpenAI CLIP](https://github.com/openai/CLIP) | Pretrained image feature extractor |
| [KerasHub](https://keras.io/keras_hub/) | Pretrained model implementation |

I acknowledge the original researchers, dataset maintainers and image rights holders whose work made these experiments possible.

The complete researcher attribution and dataset references are available in [dataset.md](docs/dataset.md).

## Usage and Licensing

Drishti was developed as a non-commercial educational project.

The original image datasets and prepared training subsets are not distributed through this repository.

Datasets, pretrained components and model artifacts remain subject to their respective usage conditions.

Permission for public redistribution of the trained classifier and hosted inference has not been fully established. Public availability of an artifact does not imply unrestricted usage rights.

Refer to [Dataset Licensing and Attribution](docs/dataset.md#14-licensing-and-attribution) for further information.

## Author

**Hoshang Warfade**

Computer Engineering

Vishwakarma Institute of Technology, Pune

[GitHub](https://github.com/Hoshang-Warfade)

---

<p align="center">
  Drishti — Exploring AI-generated image detection through machine learning and software engineering.
</p>
