# Project Decisions

This file records the important decisions made during the project and why I made them.

## 1. Dataset: GenImage

I selected GenImage because it contains both real and AI-generated images from different generators.

This will allow me to evaluate the model on images from the same generator and later test whether it works on images from a different generator.

## 2. Training Generator: Stable Diffusion 1.4

I decided to start with Stable Diffusion 1.4 instead of training on multiple generators immediately.

This keeps the initial experiment simple. Once the baseline model is trained, I can test it on an unseen generator such as ADM.

## 3. Dataset Access: Hugging Face

The official GenImage dataset files were too large to download for this project.

I used the community-hosted `nebula/GenImage-arrow` dataset on Hugging Face because it supports streaming.

This allowed me to collect selected images without downloading the entire dataset.

## 4. Development Environment: Kaggle

I selected Kaggle for dataset preparation and model training.

My laptop is currently unsuitable for GPU training because its GPU cooling fan is not working properly.

Kaggle provides GPU access and allows me to save notebooks and datasets.

## 5. Dataset Size and Splits

I decided to collect 5,000 images for the initial experiment instead of using the complete dataset.

| Split | Real | AI-generated |
|---|---:|---:|
| Training | 2,000 | 2,000 |
| Validation | 500 | 500 |

This keeps the initial training manageable within the project deadline.

Separate test data was planned for later experiments.

## 6. Sampling and Duplicate Detection

I used streaming shuffle with a fixed random seed of `42` and a buffer size of `256`.

I also used class-specific counters to collect equal numbers of real and generated images.

MD5 hashes were used to check image integrity and prevent exact duplicate images from being selected.

Streaming shuffle does not guarantee perfectly random sampling, and MD5 cannot detect visually similar images with different encodings.

## 7. Dataset Storage

I decided not to store the image dataset in GitHub because it is large and has licensing restrictions.

Instead, I created a private Kaggle Dataset containing all 5,000 images and the training and validation manifests.

Dataset: https://www.kaggle.com/datasets/hoshangwarfade/genimage-sd14-balanced-5k-subset

## 8. Separate Kaggle Notebooks

I decided to use separate notebooks for different tasks:

- `genimage-data-exploration-and-collection`: Dataset exploration and image collection.
- `genimage-dataset-preparation`: Dataset packaging and Kaggle upload.
- `ai-image-detector-model-training`: Model development.

I used a separate notebook for data preparation because Kaggle's dataset-creation interface was not showing all the saved output files correctly.

Separating these tasks also prevents me from accidentally rerunning the complete data-collection process while training the model.

## 9. Model Architecture: CLIP and MLP

I used a pretrained CLIP ViT-B/32 backbone to extract 512-dimensional image features and trained an MLP on those features. I kept CLIP frozen to reduce training time and reuse the same image embeddings across experiments.

## 10. Final Model: Experiment D

Original C3 struggled with modern generators, while Improved C3 struggled with older ones. I combined both training distributions in Experiment D to improve detection across different generators.

I selected Experiment D based on the benchmark results and the separate real-world pilot. The results are available in [training.md](training.md).

## 11. Dataset Overlap and Sample Weighting

I removed 1,300 overlapping original training records before combining the datasets. The final training set contained 11,700 images.

Instead of reducing the larger groups, I used sample weights so that original real, original AI, modern real and modern AI images contributed equally to the weighted training loss.

## 12. Checkpoint Selection

I selected the model based on balanced accuracy across both original and modern validation sets. I used the minimum of the two scores to avoid selecting a checkpoint that performed well on one distribution but poorly on the other. The selected checkpoint was epoch 8.

## 13. Image Preprocessing

I standardized image preprocessing using RGB conversion and JPEG quality 90 with 4:4:4 subsampling, followed by the CLIP image converter.

I will use the same pipeline during inference because changing preprocessing can change the image embeddings and predictions.

## 14. Model Export and Prediction Score

I exported the trained MLP and preprocessing configuration instead of packaging the entire pretrained CLIP backbone. CLIP can be loaded separately using the same KerasHub preset.

The exported reference image, embedding and prediction will be used to verify local inference. I will keep the classification threshold at 0.5 and display the sigmoid output as an AI classification score, not a guaranteed probability of authenticity.

## 15. Backend Framework (Proposed)

I am considering FastAPI instead of Django REST Framework because the application mainly needs to accept images, run model inference and return predictions.

The application does not currently require a database, user accounts or an admin panel. FastAPI provides request validation and automatic API documentation without requiring these additional components. Django REST Framework could also handle the same inference pipeline.

React is planned for the frontend. The backend framework will be finalized before API development.

## 16. Local Inference Before API Development

I will verify that the saved model produces results consistent with the Kaggle reference before integrating it with the backend. This will help separate model or dependency issues from API-related issues.

The application should load CLIP and the MLP once per serving process instead of loading them again for every prediction.



## 15. Backend Framework: FastAPI

I selected FastAPI because the application mainly needs to accept images, run model inference and return predictions.

The application does not currently require a database, user accounts or an admin panel. FastAPI provides request validation and automatic API documentation without requiring these additional components.

I used Uvicorn as the ASGI server. React is planned for the frontend.

## 16. Local Inference Before API Development

I verified the exported model using the reference image, embedding and prediction generated during model development.

The local inference results matched the reference within the numerical tolerance. This helped me verify the inference pipeline independently before integrating it with FastAPI.

CLIP and the trained MLP are loaded once per serving process using the application lifespan instead of loading them for every prediction.

## 17. Inference Engine Separation

I implemented the inference pipeline separately from the FastAPI endpoints.

This allows me to test image preprocessing, embedding extraction and classification without starting the API server. The same inference engine can be reused for local prediction and API requests.

## 18. Concurrency Strategy

I used synchronous endpoint execution for prediction because image preprocessing and model inference are blocking operations. FastAPI executes the prediction endpoint in a worker thread rather than directly on the event loop.

I used asynchronous endpoints for the root and health checks because they perform lightweight operations and do not require worker threads.

## 19. Inference Synchronization

I tested concurrent inference with and without a shared threading lock.

| Metric | Without lock | With lock |
|---|---:|---:|
| Average concurrent latency | 0.7668 s | 0.5100 s |
| Total concurrent batch time | 0.7826 s | 0.8485 s |
| Throughput | 6.39 requests/s | 5.89 requests/s |

Both approaches produced consistent predictions during the tests.

I retained the lock because serialized inference reduced average request latency in the local five-request experiment and allowed controlled access to the shared inference engine.

This also limits simultaneous inference operations, which is useful for resource-constrained deployment.

These results are based on small local experiments. Peak memory usage and production-scale performance have not been measured.

## 20. Image and Request Validation

I restricted uploaded images to JPEG, PNG and static WebP formats.

The maximum image size is 10 MiB, and the maximum image resolution is 25 million pixels. Empty, corrupted, unsupported and animated images are rejected.

I also added an 11 MiB request-body limit to restrict oversized multipart requests before endpoint execution. The additional 1 MiB allows space for multipart overhead.

Uploaded temporary files are closed after reading the required image bytes.

Embeddings and prediction scores are checked for invalid numerical values before returning a prediction.

## 21. Overload Handling

I used a bounded semaphore to limit the number of admitted prediction requests to five per serving process.

The semaphore is checked in middleware before multipart parsing and endpoint execution. If all permits are occupied, additional prediction requests receive HTTP 503.

The semaphore controls request admission, while the inference lock allows only one detector execution at a time.

I selected five as an initial capacity for the application. It is not an experimentally optimized limit.

## 22. Health Checks and Logging

I implemented a health endpoint to check whether the detector, inference lock and prediction semaphore are initialized.

The endpoint returns HTTP 503 when a required resource is unavailable. It does not execute model inference during health checks.

I used different logging levels for normal operations, invalid requests, inference failures and application initialization failures.

Middleware is used to log HTTP 413 responses because oversized request bodies can be rejected before the prediction endpoint executes.

## 23. Dependency Management

The backend was developed and tested using Python 3.13.12.

I separated runtime dependencies and development dependencies into `requirements.txt` and `requirements-dev.txt`.

The original artifact requirements were preserved as a record of the model development environment.

Although some local ML library versions differ from the original environment, the reference inference and regression tests passed using the installed versions.

The dependency compatibility check and dry-run installation also passed. Installation in a fresh environment will be verified during deployment.

