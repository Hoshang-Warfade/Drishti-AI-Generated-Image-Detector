# Deployment

## 1. Overview

Drishti is deployed on AWS EC2 using Docker Compose, with Nginx serving the React frontend and forwarding prediction requests to the FastAPI backend.

I designed the deployment to keep the application easy to reproduce, maintain and operate on a single server.

The deployment includes:

- Separate frontend and backend containers.
- Versioned model artifacts.
- Automated verification using GitHub Actions.
- Public HTTPS access.
- Request protection and resource management.
- Automatic certificate renewal.
- Automatic DNS updates.
- Scheduled EC2 startup and shutdown.

## 2. Deployment Architecture

![Drishti System Architecture](images/system-architecture.png)

The application consists of two containerized services running on a single AWS EC2 instance.

The browser communicates with Nginx over HTTPS. Nginx serves the frontend files and forwards prediction requests to FastAPI through the internal Docker network.

The backend loads the trained Experiment D classifier from a read-only artifact directory and uses a persistent Docker volume for pretrained CLIP weights.

Only the Nginx service is exposed publicly. The backend is not directly accessible from the internet.

## 3. Deployment Files

| File or directory | Purpose |
|---|---|
| `backend/Dockerfile` | Builds the backend container |
| `frontend/Dockerfile` | Builds the React frontend and Nginx container |
| `compose.yaml` | Defines the application services |
| `compose.https.yaml` | Production HTTPS configuration |
| `deploy/nginx/drishti.conf` | Local Nginx configuration |
| `deploy/nginx/drishti-https.conf` | Production Nginx configuration |
| `deploy/model-release.json` | Model version and artifact checksums |
| `deploy/host/` | Host-level maintenance scripts |
| `scripts/model_release.py` | Model packaging and retrieval |
| `.github/workflows/ci.yml` | Automated CI workflow |

Docker-specific ignore files restrict the files included in the container build context.

Model artifacts, local virtual environments, credentials and other unnecessary files are excluded from container builds.

## 4. Docker Containerization

### Backend container

The backend image uses `python:3.13-slim` as its base.

It contains the FastAPI application and the runtime dependencies required for image processing and model inference.

The backend runs Uvicorn with one worker process.

The trained classifier is not copied into the Docker image. Instead, the model artifacts are mounted at runtime.

This allows application images to be rebuilt without packaging the model again.

### Frontend container

The frontend uses a multi-stage Docker build.

The first stage uses Node.js 22 to install dependencies and generate the Vite production build.

The second stage uses Nginx to serve the generated static files.

Node.js, npm and frontend development dependencies are not required in the final runtime image.

### Container images

| Service | Image |
|---|---|
| Backend | `drishti-backend:v2` |
| Frontend | `drishti-frontend:v2` |

Keeping the services separate allows their dependencies and application code to be maintained independently.

## 5. Docker Compose

Docker Compose manages the application services, networking, persistent storage and runtime configuration.

### Service configuration

| Property | Frontend | Backend |
|---|---|---|
| Main process | Nginx | Uvicorn |
| Local container port | 8080 | 8000 |
| Production HTTPS port | 8443 | Not applicable |
| Publicly accessible in production | Yes | No |
| Restart policy | Unless stopped | Unless stopped |

The frontend depends on the backend's health check during Compose-managed startup.

### Model artifact mount

The exported model artifacts are mounted from the repository's `artifacts/` directory to `/app/artifacts` inside the backend container.

The mount is read-only to prevent the running backend from modifying the trained model and its configuration.

### Persistent CLIP cache

The pretrained CLIP weights are stored in an external Docker volume named:

```text
drishti-clip-cache
```

The volume is mounted at:

```text
/home/drishti/.cache
```

This allows cached model weights to survive container removal and recreation.

During local testing, the initial model loading operation took approximately 133 seconds, including the weight download. Loading the model from the persistent cache took approximately 2.8 seconds.

The cache significantly reduced repeated model-loading overhead.

## 6. Model Versioning

The trained Experiment D classifier is managed separately from the application source code.

The model bundle is versioned as:

```text
model-v1.0.0
```

The release configuration is maintained in `deploy/model-release.json`.

The configuration records the model version, archive filename and expected SHA-256 checksums.

The model retrieval utility verifies:

- Archive integrity.
- Expected artifact files.
- Classifier checksum.
- Reference image checksum.
- Inference configuration consistency.

This helps ensure that the application uses the intended model version.

The pretrained CLIP backbone is loaded separately through KerasHub.

Further model verification details are available in [local_inference.md](local_inference.md).

Dataset usage conditions and model redistribution considerations are documented in [dataset.md](dataset.md). The availability of model artifacts does not replace the original dataset usage conditions.

## 7. Running the Application with Docker

### Prerequisites

- Git
- Python 3.13
- Docker Engine or Docker Desktop
- Docker Compose with support for the repository's Compose configuration
- Internet access for the initial dependency and model downloads
- Access to the required model artifacts under the applicable usage conditions

The application has been tested using Linux-based Docker containers on an x86-64 CPU environment.

### Clone the repository

```bash
git clone https://github.com/Hoshang-Warfade/Drishti-AI-Generated-Image-Detector.git
cd Drishti-AI-Generated-Image-Detector
```

### Prepare the model artifacts

The model retrieval command uses the version recorded in the repository's release configuration.

```bash
python -m scripts.model_release fetch
```

On Linux, use `python3` if the `python` command is unavailable.

The verified artifacts are extracted into the `artifacts/` directory.

Review the usage conditions described in [dataset.md](dataset.md) before obtaining or using the model.

### Build the container images

```bash
docker compose build
```

### Prepare the persistent cache

For the initial setup, create the external CLIP cache volume:

```bash
docker volume create drishti-clip-cache
```

Set the cache ownership to match the backend container's non-root user:

```bash
docker run --rm --user 0 \
    --mount type=volume,source=drishti-clip-cache,target=/home/drishti/.cache \
    drishti-backend:v2 \
    chown 10001:10001 /home/drishti/.cache
```

These cache preparation steps are required only during initial setup or when creating a replacement volume.

### Start the application

```bash
docker compose up -d --no-build --wait --wait-timeout 360
```

Check the service status:

```bash
docker compose ps
```

The backend should report a healthy status.

Open the application at:

```text
http://127.0.0.1:8080
```

The default Compose configuration binds the frontend to the local machine rather than exposing it publicly.

### Verify a prediction

Run the following command from the repository root:

```bash
curl -X POST \
    -F "file=@artifacts/reference_test/sample_image.png" \
    http://127.0.0.1:8080/api/predict
```

Expected reference result:

```json
{
  "label": "Real",
  "ai_score": 0.0008172281668521464
}
```

Small numerical differences may occur across computing environments.

### View application logs

```bash
docker compose logs --tail 100
```

To follow backend logs:

```bash
docker compose logs -f backend
```

### Stop the application

```bash
docker compose down
```

The external CLIP cache volume and local model artifacts are retained for subsequent startup.

## 8. Nginx Configuration

Nginx serves the frontend production build and acts as a reverse proxy for the prediction API.

The frontend communicates using a relative API path:

```text
/api/predict
```

Nginx forwards the request internally to:

```text
http://backend:8000/predict
```

This allows the frontend and API to operate through the same public origin.

### API exposure

The public reverse proxy exposes the prediction endpoint without exposing the backend's internal development endpoints.

| Endpoint | Public access |
|---|---|
| `POST /api/predict` | Allowed |
| `GET /api/predict` | Denied |
| `/api/health` | Not exposed |
| `/api/docs` | Not exposed |
| `/api/redoc` | Not exposed |
| `/api/openapi.json` | Not exposed |

The FastAPI backend does not publish port 8000 directly on the host.

### Request protection

Since prediction requests consume computing resources, I configured the following limits:

| Control | Configuration |
|---|---|
| Maximum request body | 11 MiB |
| Per-IP prediction rate | 6 requests/minute |
| Per-IP burst allowance | 2 |
| Global prediction rate | 30 requests/minute |
| Global burst allowance | 5 |
| Per-IP connection limit | 2 |
| Global connection limit | 10 |

Requests exceeding the configured rate or connection limits receive HTTP 429.

The per-IP rate represents a sustained request rate rather than a fixed allowance that resets every minute.

### Connection and request timeouts

| Timeout | Configuration |
|---|---|
| Client header timeout | 15 seconds |
| Client body timeout | 30 seconds |
| Client response send timeout | 30 seconds |
| Backend connection timeout | 5 seconds |
| Backend send timeout | 30 seconds |
| Backend read timeout | 60 seconds |

These settings help prevent inactive or stalled connections from occupying resources unnecessarily.

They are inactivity-related timeouts rather than a strict maximum duration for every request.

### Security headers

Nginx includes the following response headers:

- Content-Security-Policy
- X-Content-Type-Options
- X-Frame-Options
- Referrer-Policy
- Permissions-Policy

The Content Security Policy restricts the sources from which the browser can load application resources.

The request limits and security headers provide additional protection alongside backend validation and concurrency controls.

They are not intended to provide complete protection against every possible attack.

## 9. Continuous Integration
![Drishti CI and Manual Deployment](images/ci-workflow.png)

The project uses GitHub Actions to automate application verification.

The workflow is maintained in:

```text
.github/workflows/ci.yml
```

### Workflow triggers

The workflow runs on:

- Pull requests targeting the main branch.
- Pushes to the main branch.
- Manual workflow execution.

### CI jobs

| Job | Verification |
|---|---|
| Backend and ML checks | Model retrieval, inference regression, API tests, concurrency tests and Python dependency auditing |
| Frontend checks | Dependency installation, linting, production build and npm auditing |
| Repository security checks | Git history secret scanning and Docker Compose configuration validation |
| Docker and Nginx integration | Container builds, health checks, security headers, API routing, request limits and recovery tests |

The four jobs run independently, allowing different parts of the application to be verified in parallel.

The workflow also retrieves the expected model artifacts and compares inference results against the corresponding reference files.

Successful workflow runs were recorded for pull requests and the main branch during deployment development.

### Deployment strategy

The current workflow implements continuous integration.

Deployment remains manual. Application changes are reviewed, verified and merged before being applied to the EC2 instance.

The CI workflow does not require AWS credentials or automatically modify the production server.

## 10. AWS Deployment

The production application is hosted on a single AWS EC2 instance.

### Instance configuration

| Property | Configuration |
|---|---|
| AWS region | Asia Pacific (Sydney) |
| Instance type | m7i-flex.large |
| Architecture | x86-64 |
| Operating system | Ubuntu 24.04 LTS |
| CPU | 2 vCPUs |
| Memory | 8 GiB |
| Storage | 30 GiB encrypted gp3 EBS |
| Model inference | CPU |
| Container runtime | Docker Engine |
| Service management | Docker Compose |

I selected a CPU-based instance because the current model inference pipeline does not require a dedicated GPU.

The instance provides sufficient resources for the application workload observed during development and deployment testing.

### Network configuration

The AWS security group restricts incoming traffic to the required ports.

| Protocol | Port | Access |
|---|---:|---|
| SSH | 22 | Restricted administrator IP |
| HTTP | 80 | Public |
| HTTPS | 443 | Public |
| FastAPI | 8000 | Not publicly exposed |

HTTP is used to redirect visitors to HTTPS.

Administrative SSH access uses key-based authentication and is restricted to the administrator's IP address.

The EC2 instance also requires IMDSv2 for access to instance metadata.

## 11. Domain and HTTPS

### Domain name

The application uses a DuckDNS hostname:

https://drishti-ai-image-detector.duckdns.org

DuckDNS provides a consistent hostname without requiring the purchase of a separate domain.

The hostname resolves to the EC2 instance's current public IP address.

### HTTPS certificate

HTTPS is provided using a Let's Encrypt certificate managed by Certbot.

I used DNS-01 validation through DuckDNS to obtain the certificate.

Certificate validation does not depend on exposing a temporary HTTP challenge endpoint.

### Production Compose configuration

The production configuration is maintained in `compose.https.yaml`.

It overrides the local frontend port bindings and mounts the production Nginx configuration and TLS certificate files.

| Host port | Container port | Purpose |
|---|---:|---|
| 80 | 8080 | HTTP-to-HTTPS redirection |
| 443 | 8443 | HTTPS website and API |

The certificate files and production Nginx configuration are mounted read-only.

The production configuration uses TLS 1.2 and TLS 1.3.

### Starting the production services

The HTTPS configuration requires valid certificates and the corresponding host directories to be prepared before startup.

On the configured production server:

```bash
sudo docker compose \
    -f compose.yaml \
    -f compose.https.yaml \
    up -d --wait --wait-timeout 360
```

Check the service status:

```bash
sudo docker compose \
    -f compose.yaml \
    -f compose.https.yaml \
    ps
```

The repository's HTTPS configuration is specific to the Drishti deployment.

Developers hosting their own instance must configure their own hostname, certificates, DNS credentials and security group before enabling public access.

## 12. Automated Server Maintenance
![Drishti Cloud Infrastructure and Automation](images/cloud-infrastructure.png)
I configured several maintenance tasks to reduce the need for manual intervention.

### Certificate renewal

Certbot's systemd timer periodically checks whether the HTTPS certificate requires renewal.

A DuckDNS authentication hook creates the required DNS validation record, and a cleanup hook removes it after validation.

After successful renewal, a deployment hook checks the Nginx configuration and reloads Nginx so that it can use the updated certificate.

The renewal process was verified using:

```bash
sudo certbot renew --dry-run --run-deploy-hooks
```

The DNS validation, cleanup and Nginx reload hooks completed successfully during the dry run.

### Automatic DNS updates

The EC2 instance uses an automatically assigned public IPv4 address rather than a fixed Elastic IP address.

Its public IP address can change after stopping and restarting the instance.

A systemd timer runs a DuckDNS update script after startup and periodically while the instance is running.

The script retrieves the current public IP address using IMDSv2 and updates the DuckDNS record.

This allows the application to retain the same hostname even when the instance's public IP address changes.

The IP-change and DNS-update process was verified during a manual EC2 stop/start test.

### Container recovery

Both application services use the Docker restart policy:

```text
unless-stopped
```

Docker is configured to start automatically when the EC2 instance boots.

The persistent model cache allows the backend to reuse previously downloaded CLIP weights.

The container restart configuration was verified through a server reboot and a manual EC2 stop/start operation.

### Maintenance files

The host maintenance scripts are preserved in `deploy/host/`.

| File | Purpose |
|---|---|
| `duckdns-hook.sh` | DNS authentication and cleanup for certificate validation |
| `duckdns-update.sh` | Update the DuckDNS public IP record |
| `drishti-reload.sh` | Validate and reload Nginx after certificate renewal |
| `drishti-dns.service` | Execute the DNS update |
| `drishti-dns.timer` | Schedule periodic DNS updates |

The scripts do not contain the DuckDNS authentication token.

The token is stored separately on the server with restricted file permissions.

The tracked host scripts are retained for maintenance and reproducibility. Their installation and service configuration are performed separately from Docker Compose.

## 13. Scheduled Operation and Cost Management

The application is intended for educational and demonstration purposes and does not require continuous overnight availability.

I configured Amazon EventBridge Scheduler to control the EC2 instance's operating schedule.

| Schedule | Time (IST) | Operation |
|---|---|---|
| `drishti-daily-start` | 9:00 AM | StartInstances |
| `drishti-daily-stop` | 1:00 AM | StopInstances |

The schedules use a dedicated IAM execution role with restricted permissions for starting and stopping the application instance.

The intended operating schedule is:

- Running: 16 hours per day.
- Stopped: 8 hours per day.

This reduces the scheduled compute runtime by approximately one-third compared with continuous operation.

Storage charges continue while the instance is stopped. Actual cloud costs also depend on applicable pricing, networking usage and account credits.

The scheduling configuration has been created and enabled. Scheduled execution requires separate verification.

The automatic container restart and DNS-update mechanisms support recovery after the instance starts.

Visitors may experience a short delay after startup while the application initializes and DNS records propagate.

AWS budget alerts are also configured to help monitor resource usage and costs.

## 14. Security Measures

Security controls are implemented at multiple layers of the deployment.

| Layer | Controls |
|---|---|
| AWS | Restricted SSH access, security groups, encrypted storage and IMDSv2 |
| Docker | Non-root backend, dropped backend capabilities and no-new-privileges |
| Model artifacts | Read-only mount and checksum verification |
| Nginx | HTTPS, security headers, API isolation, request limits and timeouts |
| FastAPI | Image validation, numerical validation, admission control and inference synchronization |
| Repository | Secret scanning and dependency auditing |

Container logs are rotated to prevent unrestricted log growth.

Credentials, private SSH keys, DNS tokens and TLS private keys are stored outside the repository.

### Container vulnerability scanning

I used Docker Scout to inspect the application container images and identify dependency and operating-system vulnerabilities.

After updating the affected dependencies and base operating-system packages, the reported critical and high-severity findings decreased.

| Severity | Initial images | Updated images |
|---|---:|---:|
| Critical | 1 | 0 |
| High | 17 | 3 |
| Combined | 18 | 3 |

This represents an approximately 83.3% reduction in reported critical and high-severity findings.

The remaining reported findings were reviewed against the installed package versions and available advisory information.

These results describe the scanned image versions at the time of testing. They do not establish that the application is free from vulnerabilities.

New image builds and dependency updates require fresh security checks.

## 15. Resource Usage

I measured the application resource usage during local container testing and after deployment to EC2.

### EC2 idle resource usage

| Service | Memory usage |
|---|---:|
| Backend | Approximately 1.08 GiB |
| Frontend | Approximately 10 MiB |

### Additional observations

| Measurement | Recorded result |
|---|---|
| Backend peak memory during local testing | Approximately 2.14 GiB |
| Combined deployed container image size | Approximately 3.63 GB |
| Persistent CLIP cache on EC2 | Approximately 606 MB |
| EC2 disk usage after deployment | Approximately 9.4 GB |

These measurements helped guide resource selection and confirmed that the application could run on a CPU-based server.

They represent the observed test workload rather than maximum possible resource usage.

## 16. Deployment Verification

The application was verified locally and after deployment to AWS.

| Verification | Result |
|---|---|
| Docker container builds | Passed |
| Backend container health check | Passed |
| Nginx integration tests | 23 checks passed |
| Per-IP connection-limit test | Passed |
| Public HTTPS access | Passed |
| Trusted browser certificate | Passed |
| HTTP-to-HTTPS redirection | Passed |
| Desktop browser prediction | Passed |
| Mobile browser prediction | Passed |
| Reference inference regression | Passed |
| Public per-IP rate limiting | Passed |
| Recovery after rate limiting | Passed |
| Internal API endpoint isolation | Passed |
| Client IP identification | Passed |
| Certificate renewal dry run | Passed |
| Server reboot recovery | Passed |
| Manual EC2 stop/start recovery | Passed |
| Automatic DNS update after IP change | Passed |
| EventBridge scheduled execution | Pending verification |

### Production inference

The public prediction endpoint was tested with the saved reference image.

The returned prediction was:

```json
{
  "label": "Real",
  "ai_score": 0.0008172281668521464
}
```

This matched the expected Kaggle prediction within the defined numerical tolerance.

### Production rate limiting

Eight prediction requests were submitted in rapid succession from the same IP address.

| HTTP status | Requests |
|---|---:|
| 200 - Successful prediction | 3 |
| 429 - Rate-limit rejection | 5 |

A subsequent prediction completed successfully after the rate limit recovered.

The Nginx logs also confirmed that requests from different client networks were identified using their respective source IP addresses.

### Internal endpoint isolation

Requests to the following public paths returned HTTP 404:

```text
/api/health
/api/docs
/api/redoc
/api/openapi.json
/api/
```

This confirmed that internal development and health endpoints were not exposed through the public reverse proxy.

## 17. Application Maintenance

Application updates are developed and verified before being deployed to the server.

The update process follows these steps:

1. Implement changes locally.
2. Submit a pull request.
3. Review the automated CI results.
4. Merge verified changes into the main branch.
5. Update the deployment checkout to the reviewed commit.
6. Rebuild or recreate the affected containers as required.
7. Verify container health and the reference prediction.

The model artifacts are managed independently of application updates.

A new model version requires its own verified artifacts, configuration, reference predictions and corresponding release manifest.

This prevents unrelated application updates from changing the deployed classifier unintentionally.

## 18. Troubleshooting

| Issue | Checks |
|---|---|
| Backend container is unhealthy | Model artifacts, cache permissions and backend logs |
| Website is unreachable | EC2 instance state, security group, DNS and frontend container |
| HTTPS connection fails | Certificate validity, hostname and Nginx configuration |
| HTTP 429 | Prediction rate or connection limit |
| HTTP 503 | Backend admission capacity or application readiness |
| HTTP 502 | Backend availability and Docker networking |
| HTTP 504 | Backend response timeout |
| Domain resolves to an old IP | DuckDNS update service and DNS cache |

Useful diagnostic commands on the production server:

```bash
sudo docker compose \
    -f compose.yaml \
    -f compose.https.yaml \
    ps
```

```bash
sudo docker logs --tail 100 drishti-backend-1
sudo docker logs --tail 100 drishti-frontend-1
```

```bash
sudo journalctl -u drishti-dns.service -b --no-pager
```

```bash
sudo systemctl status certbot.timer drishti-dns.timer
```

## 19. Conclusion

The deployment brings the trained Experiment D model, FastAPI backend and React frontend together as a complete web application.

Docker provides a consistent runtime environment, Nginx manages public access and HTTPS, and GitHub Actions automates application verification.

The deployment also includes request protection, model integrity checks, persistent caching and automated maintenance.

The architecture is intentionally designed around a single server to keep operational complexity and resource usage manageable.

Additional application details are available in [application.md](application.md), and the reasoning behind the main technical choices is documented in [decisions.md](decisions.md).
