# Application Architecture and Implementation

## 1. Overview

After completing model development and local inference verification, I developed Drishti as a full-stack web application that allows users to upload an image and receive an AI-generated image classification result.

The application consists of two main components:

- A React frontend for image selection, preview, validation and prediction results.
- A FastAPI backend for image processing, model inference and resource management.

The frontend communicates with the backend through a REST API.

I kept the application focused on image classification without introducing user accounts, databases or unnecessary external services.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| React | Component-based user interface |
| Vite | Frontend development and production build |
| JavaScript | Frontend application logic |
| CSS | Styling and responsive design |
| Fetch API | Frontend-backend communication |
| Oxlint | JavaScript linting |
| Python | Backend development |
| FastAPI | REST API framework |
| Uvicorn | ASGI server |
| Pydantic | API response validation |
| TensorFlow and Keras | Model inference |
| KerasHub | Pretrained CLIP backbone |
| NumPy | Numerical operations |
| Pillow | Image processing and validation |

The application is containerized using Docker and deployed on AWS EC2 with Nginx as the web server and reverse proxy.

Deployment details are available in [deployment.md](deployment.md).

## 3. Application Architecture

![Drishti System Architecture](images/system-architecture.png)

## 4. Frontend Implementation

### 4.1 Design approach

I wanted the interface to be simple enough for users who have no knowledge of machine learning.

The application uses a forest-green colour scheme, a clean layout and a dedicated image-analysis workspace.

The interface is designed around a single primary task: uploading and analyzing an image.

The application is a responsive single-page website with sections explaining its purpose, the detection process and the interpretation of results.

Since separate application pages were not required, I used anchor-based navigation instead of introducing a routing library.

### 4.2 Frontend structure

```text
frontend/
├── public/
├── src/
│   ├── components/
│   ├── services/
│   │   └── api.js
│   ├── App.jsx
│   ├── App.css
│   ├── index.css
│   └── main.jsx
├── index.html
├── package.json
├── package-lock.json
└── vite.config.js
```

I divided the interface into reusable React components rather than keeping all application logic in a single component.

| Component | Responsibility |
|---|---|
| `Header` | Branding and navigation |
| `Hero` | Introduction to the application |
| `ImageDetector` | Main image-analysis workspace and state management |
| `ImageUpload` | File selection and drag-and-drop |
| `ImagePreview` | Selected image preview and file information |
| `PredictionResult` | Classification result and AI score |
| `HowItWorks` | Explanation of the detection process |
| `About` | Project information |
| `Footer` | Project references and repository link |

The API communication logic is maintained separately in `services/api.js`.

This separation keeps the interface components focused on presentation and user interaction.

### 4.3 Image upload

The application supports two methods of selecting an image:

- Selecting a file through the browser's file picker.
- Dragging and dropping an image into the upload area.

Only one image can be analyzed at a time.

The upload component provides visual feedback when a file is dragged over the upload area.

I also added global drag-and-drop handling to prevent the browser from accidentally opening an image in a new tab when it is dropped outside the intended upload area.

A drag counter is used to maintain the correct drag state when the pointer moves across nested elements inside the upload area.

### 4.4 Client-side validation

The frontend validates selected files before submitting them to the backend.

| Validation | Requirement |
|---|---|
| File count | One image |
| Supported formats | JPEG, PNG and WebP |
| Maximum file size | 10 MiB |
| Empty files | Rejected |

Client-side validation provides immediate feedback and avoids unnecessary network requests for obviously invalid files.

However, browser-provided file information cannot be trusted as the only validation mechanism.

The backend performs additional checks on the actual image content, resolution, format and integrity.

Animated images are also rejected by the backend.

### 4.5 Image preview and memory management

After a valid image is selected, the frontend displays its preview along with its filename and file size.

The preview is generated locally using the browser's object URL API.

This allows the selected image to be displayed without first uploading it to the server.

Object URLs are revoked when the selected image changes or the preview component is removed. This prevents unused object URLs from retaining browser resources unnecessarily.

Users can replace or remove the selected image before submitting it for analysis.

### 4.6 State management

The `ImageDetector` component manages the state required for image analysis.

| State | Purpose |
|---|---|
| `selectedFile` | Stores the currently selected image |
| `prediction` | Stores the prediction returned by the backend |
| `isLoading` | Tracks whether a prediction request is in progress |
| `error` | Stores validation or request errors |

I used React's built-in state management because the application has a relatively small and contained interaction flow.

A separate global state management library was not required.

The interface changes according to the current application state:

| Application state | Interface behaviour |
|---|---|
| No image selected | Display the upload area |
| Image selected | Display preview and analysis controls |
| Prediction in progress | Display loading feedback |
| Prediction successful | Display classification result |
| Request failed | Display an error and allow retry |

During an active prediction request, image replacement and removal are restricted to prevent inconsistent application state.

### 4.7 Prediction results

The prediction result displays:

- The predicted label.
- The AI classification score.
- A visual representation of the score.
- A short explanation of how the result should be interpreted.

The two possible labels are `Real` and `AI-generated`.

The displayed score comes directly from the backend. It is not a randomly generated or simulated confidence value.

I included a disclaimer because the classifier's sigmoid output is not a calibrated probability of image authenticity.

After viewing the result, users can select **Analyze Another Image** to reset the analysis workspace and return to the upload section.

### 4.8 Error handling and user experience

The frontend handles validation errors, network failures and unsuccessful API responses.

When a prediction request fails, the selected image is preserved so that users can retry without selecting it again.

The interface also provides appropriate feedback when the server is busy or when the request rate limit has been exceeded.

I avoided automatic prediction retries because repeated requests could create additional inference work or contribute to server overload.

The loading state is cleared after the request completes, whether it succeeds or fails.

## 5. Backend Implementation

### 5.1 Backend structure

```text
backend/
└── app/
    ├── main.py
    ├── inference.py
    ├── schemas.py
    └── exceptions.py

artifacts/
scripts/
requirements.txt
requirements-dev.txt
```

| File | Responsibility |
|---|---|
| `main.py` | API endpoints, application lifecycle, middleware and concurrency control |
| `inference.py` | Model loading, image validation, preprocessing and inference |
| `schemas.py` | Prediction response validation |
| `exceptions.py` | Custom image validation and inference exceptions |
| `artifacts/` | Trained classifier, configuration and reference files |
| `scripts/` | Verification and integration tests |
| `requirements.txt` | Runtime dependencies |
| `requirements-dev.txt` | Development and testing dependencies |

I selected FastAPI because the application mainly requires an endpoint for accepting images and returning model predictions.

It provides request validation, automatic API documentation and straightforward integration with Python-based machine learning libraries.

Uvicorn is used as the ASGI server.

### 5.2 Reusable inference engine

I implemented the prediction logic in a reusable `ImageDetector` class instead of placing the complete machine learning pipeline inside the API endpoint.

The inference engine is responsible for:

1. Loading the saved classifier and preprocessing configuration.
2. Loading the pretrained CLIP image encoder.
3. Validating and decoding the uploaded image.
4. Applying the required image preprocessing.
5. Extracting a 512-dimensional CLIP embedding.
6. Running the trained MLP classifier.
7. Validating the numerical output.
8. Returning the predicted label and classification score.

The inference engine follows the same preprocessing configuration used during Experiment D development.

Separating inference from API handling allows the model to be tested without starting the web server.

The reference inference verification is documented in [local_inference.md](local_inference.md).

### 5.3 Application lifecycle

The pretrained CLIP encoder and trained MLP must be initialized before the application can process predictions.

Loading these models for every request would introduce unnecessary processing time and resource usage.

I used FastAPI's lifespan mechanism to initialize the following resources during application startup:

- Shared image detector.
- Inference lock.
- Prediction admission semaphore.

These resources are stored in the application state and reused by incoming requests.

If model initialization fails, application startup fails rather than accepting requests without a working detector.

The application releases its references to the initialized resources during shutdown.

## 6. API Design

### 6.1 Available endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Basic API information |
| GET | `/health` | Application readiness check |
| POST | `/predict` | Image classification |
| GET | `/docs` | Interactive Swagger documentation |
| GET | `/redoc` | Alternative API documentation |
| GET | `/openapi.json` | OpenAPI schema |

The API documentation endpoints are available during local development but are not exposed through the public production reverse proxy.

### 6.2 Prediction request

The prediction endpoint accepts a multipart form request containing an image in the `file` field.

```bash
curl -X POST \
    -F "file=@artifacts/reference_test/sample_image.png" \
    http://127.0.0.1:8000/predict
```

Example response:

```json
{
  "label": "Real",
  "ai_score": 0.0008172309026122093
}
```

### 6.3 Response validation

The prediction response is validated using Pydantic.

| Field | Type | Description |
|---|---|---|
| `label` | String | Real or AI-generated |
| `ai_score` | Float | Classification score between 0 and 1 |

The classifier uses a decision threshold of 0.5.

```python
label = "AI-generated" if ai_score >= 0.5 else "Real"
```

### 6.4 Health endpoint

The health endpoint checks whether the detector, inference lock and admission semaphore have been initialized.

Example healthy response:

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

The endpoint returns HTTP 503 if the required application resources are unavailable.

It performs a lightweight readiness check rather than running a complete model prediction.

This allows it to be used for regular container health checks without repeatedly executing the inference pipeline.

## 7. Backend Validation and Resource Management

### 7.1 Request limits

| Parameter | Value |
|---|---|
| Maximum image file size | 10 MiB |
| Maximum request-body size | 11 MiB |
| Maximum image pixel count | 25,000,000 |
| Supported formats | JPEG, PNG and static WebP |
| Animated images | Not supported |

The request-body limit is larger than the image-size limit because multipart requests include additional information such as boundaries and file headers.

### 7.2 Image validation

The backend rejects:

- Empty files.
- Invalid or corrupted images.
- Unsupported image formats.
- Oversized files.
- Images exceeding the maximum pixel count.
- Animated images.

The actual image format is checked using Pillow rather than relying only on the file extension or client-provided MIME type.

The uploaded filename is not used to construct a server-side storage path.

### 7.3 Numerical validation

The inference engine checks that the extracted embeddings and classification scores contain valid numerical values.

Non-finite values such as NaN and infinity are rejected.

Classification scores outside the range of 0 to 1 are also rejected.

These checks prevent invalid model outputs from being returned as successful predictions.

### 7.4 File resource management

The backend uses a bounded read operation when reading uploaded files.

The underlying uploaded file is closed after its contents have been read and before waiting for inference execution.

The application does not maintain a persistent image-upload history or store uploaded images in a database.

Temporary files may be used by multipart upload handling and reverse-proxy buffering while processing requests.

## 8. Concurrency and Overload Handling

Machine learning inference is more computationally expensive than serving a normal API response.

I investigated how the backend behaved when multiple requests arrived at the same time and introduced controls to manage the shared inference engine.

### 8.1 Synchronous and asynchronous endpoints

Uvicorn handles HTTP connections using an asynchronous event loop.

The root and health endpoints use asynchronous functions because they perform lightweight operations.

The prediction endpoint uses a synchronous function because image preprocessing and TensorFlow inference involve blocking operations.

FastAPI executes the synchronous endpoint in a worker thread, allowing the event loop to continue handling other requests.

### 8.2 Shared inference lock

Initially, I allowed multiple worker threads to execute inference concurrently using the same detector.

The concurrency tests produced consistent predictions, but simultaneous inference increased average request latency compared with the locked configuration.

I introduced a shared `threading.Lock` to control access to the inference engine.

Only one request can execute the detector's validation, preprocessing and model inference pipeline at a time.

Other HTTP requests can still be received and processed concurrently.

The lock is managed using a context manager so that it is released even if inference raises an exception.

### 8.3 Admission control

An inference lock alone does not prevent a large number of requests from waiting for access to the detector.

To control the amount of admitted work, I introduced a `BoundedSemaphore` with five permits.

Incoming prediction requests attempt to acquire a permit before multipart request parsing and endpoint execution.

When all permits are occupied, additional requests receive HTTP 503 instead of being admitted into an increasingly large backlog.

| Configuration | Value |
|---|---|
| Maximum admitted prediction requests | 5 per process |
| Maximum simultaneous detector executions | 1 per process |
| Admission method | Non-blocking permit acquisition |
| Overload response | HTTP 503 |

An admitted request may be uploading an image, processing its request, waiting for inference or completing its response.

The semaphore permit is released after downstream processing returns or raises an exception.

The root and health endpoints are not restricted by the prediction semaphore.

### 8.4 Request processing flow

![Prediction Request Lifecycle](images/prediction-request-flow.png)

The admission semaphore limits the number of admitted prediction requests to five per serving process, while the inference lock allows only one detector execution at a time.

Acquired resources are released even when request processing or inference fails, allowing the application to continue handling subsequent requests.

Both concurrency controls operate within the serving process.

### 8.5 Single-worker deployment

The production backend runs with one Uvicorn worker process.

Each additional worker process would load its own inference engine and maintain separate concurrency controls.

I selected a single worker to avoid unnecessary model duplication and to keep resource usage manageable on the deployed EC2 instance.

The five-request admission limit is an initial configuration selected for the expected workload of the application.

## 9. Concurrency Performance Investigation

Before finalizing the concurrency strategy, I compared the backend with and without the inference lock.

The comparison used five concurrent requests with the same reference image after an initial warm-up.

| Metric | Without lock | With lock |
|---|---:|---:|
| Sequential batch time | 0.8486 s | 0.8477 s |
| Concurrent batch time | 0.7826 s | 0.8485 s |
| Average concurrent latency | 0.7668 s | 0.5100 s |
| Minimum request latency | 0.7405 s | 0.1743 s |
| Maximum request latency | 0.7808 s | 0.8456 s |
| Concurrent throughput | 6.39 requests/s | 5.89 requests/s |
| Prediction mismatches | 0 | 0 |

Adding the inference lock reduced average concurrent request latency by approximately 33.5%.

However, aggregate throughput decreased by approximately 7.8%.

With the lock, requests completed progressively instead of all requests competing for inference resources at the same time.

I retained the lock because it provided controlled access to the shared inference engine and allowed earlier requests to complete sooner.

No prediction mismatches were observed in either configuration. The lock was introduced as a resource-management decision rather than a fix for an observed race condition.

These measurements were obtained from a small local experiment and do not represent production network throughput.

## 10. Frontend-Backend Integration

### 10.1 API communication

The frontend uses the browser's Fetch API to communicate with the backend.

Since the application requires a single main prediction endpoint, a separate HTTP client library was not necessary.

The selected image is submitted using `FormData` in the `file` field.

The browser automatically generates the multipart request boundary.

API communication is maintained in:

```text
frontend/src/services/api.js
```

The API service is responsible for:

- Constructing prediction requests.
- Handling unsuccessful HTTP responses.
- Parsing the returned JSON.
- Handling network failures.
- Validating the returned label and score.

The frontend verifies that the returned label is supported and that the classification score is a finite number between 0 and 1 before displaying the result.

### 10.2 Development and production routing

The frontend uses a relative API path.

```text
/api/predict
```

During development, Vite forwards this request to the local FastAPI server.

During production, Nginx performs the reverse-proxy operation.

| Environment | Browser request | Backend destination |
|---|---|---|
| Development | `/api/predict` | `127.0.0.1:8000/predict` |
| Production | `/api/predict` | `backend:8000/predict` |

The proxy removes the `/api` prefix before forwarding the prediction request.

This allows the same frontend request path to work in both environments without hardcoding the production server's address.

It also keeps normal application requests same-origin, avoiding the need for an unrestricted CORS configuration.

### 10.3 Error response handling

The frontend and backend use HTTP status codes to communicate unsuccessful requests.

| HTTP status | Meaning |
|---|---|
| 200 | Successful prediction |
| 400 | Invalid or unsupported image |
| 413 | Image or request-body size limit exceeded |
| 422 | Missing upload field or request validation failure |
| 429 | Reverse-proxy rate or connection limit exceeded |
| 500 | Internal application or inference failure |
| 502 | Backend unavailable through the reverse proxy |
| 503 | Server busy or application resources unavailable |
| 504 | Reverse-proxy timeout |

The frontend converts these responses into understandable messages.

HTTP 429 is generated by the production reverse proxy, while HTTP 503 is used by the backend for admission control and unavailable resources.

## 11. Backend Error Handling and Logging

The backend uses custom exceptions to distinguish invalid image inputs from internal inference failures.

| Exception | Purpose |
|---|---|
| `InvalidImageError` | Invalid, corrupted or unsupported input |
| `InferenceError` | Model inference or numerical validation failure |

Invalid images receive HTTP 400 responses.

Internal inference failures are logged on the server and returned to clients as controlled HTTP 500 responses without exposing internal exception tracebacks.

Application logging records important events such as:

- Application startup and shutdown.
- Successful predictions.
- Invalid and oversized uploads.
- Admission-control rejections.
- Internal inference failures.

Logging middleware also records HTTP 413 responses generated during request-body processing and endpoint-level file validation.

These logs help identify failures and rejected requests during development and deployment.

## 12. Production Request Protection

The production application includes additional request controls at the Nginx reverse-proxy layer.

| Control | Configuration |
|---|---|
| Per-IP prediction rate | 6 requests per minute |
| Per-IP burst allowance | 2 |
| Global prediction rate | 30 requests per minute |
| Global burst allowance | 5 |
| Per-IP prediction connection limit | 2 |
| Global prediction connection limit | 10 |

The rate limits control how frequently prediction requests can arrive.

The connection limits restrict simultaneous prediction requests at the reverse-proxy layer.

The backend semaphore and inference lock provide additional control over admitted requests and detector execution.

These controls address different parts of the request-processing pipeline.

The backend port is not published directly to the internet. Nginx forwards prediction requests through the internal Docker network.

The public reverse proxy does not expose internal health or interactive API documentation endpoints.

Further infrastructure and security details are available in [deployment.md](deployment.md).

## 13. Running the Application Locally

The application can be developed and tested locally without deploying it to AWS.

### 13.1 Prerequisites

- Python 3.13
- Node.js 22
- npm
- Git
- Experiment D model artifacts

The application dependencies are maintained in `requirements.txt`, `requirements-dev.txt` and the frontend's package files.

### 13.2 Backend setup

Run the following commands from the repository root.

Create a Python virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the runtime dependencies:

```bash
python -m pip install -r requirements.txt
```

The Experiment D inference artifacts must be available in the `artifacts/` directory.

Model artifact preparation and versioning are explained in [local_inference.md](local_inference.md).

Start the backend:

```bash
python -m uvicorn backend.app.main:app --reload
```

The backend is available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

The initial loading of the pretrained CLIP backbone may require network access if the weights are not already cached.

### 13.3 Frontend setup

Open a separate terminal from the repository root.

```bash
cd frontend
npm ci
npm run dev
```

The development application is available at:

```text
http://localhost:5173
```

Vite forwards prediction requests to the running FastAPI server.

### 13.4 Frontend production build

```bash
cd frontend
npm run build
```

Vite generates the production frontend files in `frontend/dist/`.

The deployed application uses Nginx to serve these static files rather than running the Vite development server.

## 14. Testing and Verification

I developed and tested the application incrementally, verifying individual features before integrating the complete system.

### 14.1 Frontend verification

The frontend was tested manually throughout development.

| Feature | Verification result |
|---|---|
| File selection | 9/9 checks passed |
| Client-side validation | 9/9 checks passed |
| Image preview | 11/11 checks passed |
| Drag-and-drop | 12/12 checks passed |
| Global drop prevention | 5/5 checks passed |
| Image replacement and removal | 14/14 checks passed |

The interface was also tested for loading feedback, prediction display, error handling, retry behaviour, application reset and responsive layout.

### 14.2 Frontend code quality and build

Oxlint was used to check frontend JavaScript code.

The recorded frontend verification reported no lint warnings or errors.

The Vite production build also completed successfully.

The frontend lint and build checks are included in the GitHub Actions workflow.

### 14.3 Backend verification

The following verification scripts were executed successfully during backend development.

| Script | Result |
|---|---|
| `verify_mlp.py` | Passed |
| `verify_clip.py` | Passed |
| `verify_inference.py` | Passed |
| `verify_detector.py` | Passed |
| `verify_validation.py` | 7 tests passed |
| `verify_numerical.py` | 8 tests passed |
| `verify_api.py` | 19 tests passed |
| `verify_concurrency.py` | Passed |
| `verify_concurrency_mixed.py` | Passed |

The API integration tests use FastAPI's TestClient.

The tested scenarios include successful predictions, invalid image inputs, oversized uploads, missing files, simulated inference failures, resource availability and recovery after overload.

The tests also verify that the inference lock is released after an internal inference exception.

### 14.4 Concurrent prediction verification

Concurrent requests were tested using Python's `ThreadPoolExecutor`.

I also tested concurrent requests containing different images and compared each result against its corresponding sequential prediction.

A thread barrier was used to increase overlap between client requests.

The final local concurrency regression produced the following results:

| Metric | Result |
|---|---:|
| Sequential batch time | 0.8687 s |
| Concurrent batch time | 0.9657 s |
| Average concurrent request latency | 0.5683 s |
| Concurrent throughput | 5.18 requests/s |
| Prediction mismatches | 0 |

The test involved five sequential requests and five concurrent requests after an initial warm-up.

These measurements were obtained using TestClient and do not include actual network transmission time.

### 14.5 Frontend-backend integration testing

After integrating the frontend and backend, I tested the application through the actual Vite development proxy.

The integration tests verified:

- Reference prediction consistency.
- Rejection of corrupted images.
- Rejection of animated images.
- Rejection of images exceeding the allowed resolution.
- Concurrent request handling.
- Admission-control rejection.
- Successful recovery after overload.

The overload test submitted ten concurrent prediction requests.

| HTTP response | Requests |
|---|---:|
| 200 - Successful prediction | 5 |
| 503 - Admission-control rejection | 5 |

A subsequent prediction completed successfully.

The integration tests therefore verified that overload rejection did not leave the application in an unusable state.

### 14.6 Production integration testing

The deployed application was tested through its public HTTPS endpoint.

The tests verified website access, successful image upload, model prediction, trusted HTTPS and HTTP-to-HTTPS redirection.

The per-IP rate-limiting test submitted eight prediction requests in rapid succession.

| HTTP response | Requests |
|---|---:|
| 200 - Successful prediction | 3 |
| 429 - Rate-limit rejection | 5 |

The first request and two requests within the configured burst allowance were accepted.

After the rate limit recovered, the reference prediction completed successfully.

The public prediction endpoint returned:

```json
{
  "label": "Real",
  "ai_score": 0.0008172281668521464
}
```

The score matched the original Kaggle reference within the defined numerical tolerance.

The internal health and API documentation endpoints were also verified to be inaccessible through the public reverse proxy.

### 14.7 Automated checks

The project uses GitHub Actions to automate backend verification, frontend linting, production builds, repository security checks and Docker integration tests.

The CI workflow helps identify unintended changes before they are merged into the main branch.

The deployment process and CI workflow are documented in [deployment.md](deployment.md).

## 15. Design Scope and Future Improvements

The application provides a complete image-analysis workflow, from browser-based image selection to backend model inference and result presentation.

The current architecture is intentionally kept simple to suit the available computing resources and expected educational project workload.

Possible future improvements include:

- Client-side request cancellation and additional accessibility testing.
- More detailed inference resource profiling.
- Evaluation of alternative model-serving configurations.
- Larger workload and performance testing.

The current inference lock does not guarantee first-in-first-out request ordering, and concurrency controls operate independently within each serving process.

Model accuracy and generalization limitations are discussed separately in [training.md](training.md).

## 16. Summary

Developing Drishti involved more than integrating a trained classifier into a web interface.

I implemented a responsive React frontend, reusable inference engine, REST API, image validation, error handling, concurrency management and automated verification.

The frontend and backend were tested independently before being integrated and deployed.

The final application provides a complete image classification workflow while keeping model development, application logic and deployment infrastructure separate and maintainable.
