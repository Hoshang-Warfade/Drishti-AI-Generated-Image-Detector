# Technical Decisions

## Overview

During the development of Drishti, I made several technical decisions based on experimental results, available computing resources and application requirements.

This document explains the reasoning behind the main decisions made throughout model development, application development and deployment.

## 1. Model Architecture

### CLIP instead of EfficientNetB0

I initially experimented with both EfficientNetB0 and CLIP as pretrained feature extractors.

CLIP produced better classification results on the shared evaluation dataset and achieved stronger ROC-AUC scores across the initial held-out evaluations.

Based on these results, I selected CLIP ViT-B/32 as the feature extractor for further development.

### Frozen backbone instead of fine-tuning

I kept the pretrained CLIP backbone frozen and trained a separate classifier using its image embeddings.

This reduced the computational requirements and allowed me to reuse extracted embeddings across multiple experiments.

It also made it easier to compare different classifiers and training datasets without repeatedly training the image encoder.

Fine-tuning the backbone could be explored in future work, but it would require additional computing resources and experimentation.

### MLP instead of Logistic Regression

The initial CLIP-based classifier used Logistic Regression.

During the ablation study, replacing Logistic Regression with an MLP improved the measured performance across all three historical test datasets using the same original CLIP features.

I therefore retained the MLP classifier for subsequent experiments.

The complete experimental comparison is available in [experiments.md](experiments.md).

## 2. Training Strategy

### Multi-generator and mixed-distribution training

The initial experiments showed that training on images from a single generator did not provide consistent performance on unseen generators.

Training on multiple generators improved detection on several evaluation datasets.

However, training exclusively on modern generators reduced detection performance on older generators.

I combined both training distributions in Experiment D to obtain a better overall balance across different image sources.

### Sample weighting instead of undersampling

After removing overlapping images, the combined training dataset contained groups of different sizes.

Instead of discarding additional training images, I assigned sample weights so that each of the four training groups contributed equally to the total sample weight.

This allowed me to retain the available images while balancing the training objective across classes and dataset origins.

### Separate validation datasets

I retained separate validation datasets for older and modern image distributions.

The final checkpoint was selected by maximizing the lower balanced accuracy of the two validation datasets.

This helped avoid selecting a model that performed well on one distribution but poorly on the other.

Further details are available in [training.md](training.md).

## 3. Consistent Image Preprocessing

During the initial experiments, I observed that real and generated images had different file formats and resolution patterns.

Further testing showed that JPEG recompression could significantly affect classification results.

For the final model, I standardized image preprocessing using RGB conversion, JPEG quality 90, 4:4:4 chroma subsampling and the CLIP image converter.

The same configuration is used during model development and application inference.

This ensures preprocessing consistency, although it does not eliminate every source of dataset bias.

## 4. Application Technology

### FastAPI

I chose FastAPI because the backend mainly requires an API for accepting images and returning model predictions.

Its request validation, automatic API documentation and compatibility with Python machine learning libraries made it suitable for the application.

Since Drishti does not require user accounts, database models or an administrative interface, a larger web framework was unnecessary.

### React and Vite

I selected React to divide the user interface into reusable components and manage the different states of image analysis.

Vite provides a straightforward development environment and generates optimized static files for deployment.

I used plain CSS for styling and React's built-in state management because the application does not require a complex frontend architecture.

### Native Fetch API

The frontend primarily communicates with a single prediction endpoint.

The browser's Fetch API provides the required support for multipart file uploads and HTTP response handling.

A separate HTTP client library was therefore unnecessary.

### No database or user accounts

The application processes an uploaded image and returns a classification result.

There is no requirement to maintain user profiles, prediction history or persistent image collections.

Avoiding these components keeps the application simpler and reduces unnecessary data storage.

Temporary request buffering may still occur during upload processing.

## 5. Inference and Resource Management

### Reusable inference engine

I separated the model inference logic from the API endpoints.

This allowed me to verify model predictions independently before integrating the classifier with FastAPI.

It also keeps model-related changes separate from HTTP request handling.

### Model initialization during startup

Loading the CLIP encoder and classifier for every prediction would introduce unnecessary overhead.

I initialize the detector once during application startup and reuse it across incoming requests.

The application also provides a lightweight health endpoint to check whether the required resources have been initialized.

### Inference lock

During local concurrency testing, I compared simultaneous inference with serialized detector execution.

Introducing an inference lock reduced average request latency by approximately 33.5% in the five-request experiment, although aggregate throughput decreased slightly.

I retained the lock to provide controlled access to the shared inference engine.

### Admission control

An inference lock limits simultaneous detector execution but does not restrict how many requests can wait for it.

I introduced a bounded semaphore with five permits to limit the number of admitted prediction requests.

Additional requests are rejected when all permits are occupied.

This prevents an unnecessarily large backlog of prediction work and allows the application to recover after temporary overload.

### Single Uvicorn worker

Each worker process would load a separate copy of the inference engine.

I selected a single Uvicorn worker to avoid unnecessary model duplication and keep memory usage manageable on the available server.

This configuration suits the expected workload of the application, although larger workloads would require further performance evaluation.

The complete implementation and concurrency test results are available in [application.md](application.md).

## 6. Model Artifact Management

I manage the trained classifier separately from the application source code using a versioned model release.

This allows the model and application to have separate version histories.

The release configuration records the expected artifact checksums, and the retrieval utility verifies the downloaded model bundle before extraction.

I also preserved a reference image, embedding and prediction result to verify inference consistency across different environments.

This makes model changes easier to manage without unintentionally changing the application's expected inference behaviour.

Model reproducibility is documented in [local_inference.md](local_inference.md).

Dataset usage conditions and model redistribution considerations are described in [dataset.md](dataset.md).

## 7. Containerization and Web Server

### Docker

I chose Docker to package the application with its runtime dependencies and reduce differences between local and cloud environments.

This was particularly useful because the backend depends on several machine learning libraries.

The frontend and backend are packaged as separate container images so they can be built and maintained independently.

### Docker Compose

The application requires only two services: the frontend web server and the inference backend.

Docker Compose provides a convenient way to manage their networking, volumes, health checks and startup configuration.

A larger container orchestration platform was not required for a single-server deployment.

### Persistent model cache

The pretrained CLIP backbone is loaded separately from the trained classifier.

I configured a persistent Docker volume for the CLIP cache so that recreating the backend container does not require downloading the pretrained weights again.

The trained model artifacts are mounted separately with read-only access.

### Nginx instead of the Vite development server

Vite is used during frontend development and to generate the production build.

For deployment, I use Nginx to serve the generated HTML, CSS and JavaScript files.

Nginx also forwards prediction requests to FastAPI and provides HTTPS termination, request limits and security headers.

Only the frontend web server is exposed publicly. The backend communicates with Nginx through the internal Docker network.

## 8. Automated Verification

I introduced automated tests throughout development to verify model reproducibility, image validation, API behaviour, concurrent requests and application recovery.

GitHub Actions runs the project's verification checks when changes are submitted through pull requests or pushed to the main branch.

The workflow covers backend verification, frontend linting and builds, repository security checks and container integration tests.

Deployment remains manual so that changes can be reviewed before being applied to the running server.

Automatic deployment was not necessary for the current project scope.

## 9. Cloud Deployment

### AWS EC2

I selected AWS EC2 because it provides control over the operating system, container runtime, networking and application resources.

The application runs on a single CPU-based instance.

A dedicated GPU was not required for the current inference workload.

Using one instance keeps the deployment manageable without introducing additional distributed infrastructure.

### DNS and HTTPS

I used DuckDNS to provide a consistent hostname without purchasing a domain.

Since the instance's public IP address can change after a stop and start operation, I configured automatic DNS updates.

HTTPS is provided using a Let's Encrypt certificate, with automated renewal configured through Certbot.

This allows the browser to communicate with the deployed application over an encrypted connection.

### Request protection

The public application accepts image uploads, which can consume computing resources.

I configured request-size limits, rate limits, connection limits and restricted API exposure through Nginx.

These controls work alongside the backend's admission semaphore and inference lock to manage incoming prediction requests.

### Scheduled instance operation

The application does not require continuous overnight availability.

I configured Amazon EventBridge Scheduler to stop the EC2 instance at 1 AM IST and start it at 9 AM IST each day.

This is intended to reduce compute costs while keeping the application available during most of the day.

The scheduler uses a restricted IAM role with start and stop permissions for the application instance.

Automatic container restart and DNS updates support application recovery when the instance starts again.

Further infrastructure details are available in [deployment.md](deployment.md).

## 10. Overall Design Approach

Throughout development, I tried to keep the architecture appropriate for the actual requirements of the project.

Model choices were guided by experimental results, while application and deployment choices were guided by usability, maintainability and available computing resources.

The result is a complete image classification application with separate model, frontend, backend and deployment components that can be maintained and improved independently.
