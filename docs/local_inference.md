# Local Inference and Model Verification

## 1. Objective

Before integrating the trained model with the backend, I wanted to verify that the exported Experiment D classifier could reproduce the inference results obtained on Kaggle.

I tested the classifier, CLIP feature extractor and complete inference pipeline separately. This made it easier to identify the source of any differences between the training and local environments.

## 2. Local Environment

The initial inference verification was performed on Windows using a Python virtual environment.

| Dependency | Version |
|---|---|
| Python | 3.13.12 |
| TensorFlow | 2.20.0 |
| Keras | 3.15.1 |
| KerasHub | 0.32.0 |
| NumPy | 2.5.4 |
| Pillow | 13.0.0 |

All local inference tests were performed on CPU without requiring a dedicated GPU.

The application dependencies are maintained in the root `requirements.txt` file.

## 3. Model Artifacts

The Experiment D inference bundle exported from Kaggle contains the following files:

```text
artifacts/
├── experiment_d_best.keras
├── clip_converter_config.json
├── inference_config.json
├── preprocessing_reference.py
├── training_reference.json
├── environment_versions.json
├── requirements.txt
└── reference_test/
    ├── sample_image.png
    ├── expected_embedding.npy
    └── expected_output.json
```

The `.keras` file contains the trained MLP classifier, including its normalization state.

The pretrained CLIP backbone is loaded separately using the KerasHub `clip_vit_base_patch32` preset.

The saved configuration ensures that the application uses the same preprocessing parameters, feature dimensions, classification threshold and label mapping established during model development.

## 4. Inference Verification

I divided the initial verification into three stages.

### MLP verification

I passed the saved reference embedding directly to the exported MLP classifier and compared its output with the expected Kaggle prediction.

| Metric | Result |
|---|---|
| Input embedding shape | (1, 512) |
| Absolute score difference | 4.07e-10 |
| Verification | Passed |

This confirmed that the exported classifier reproduced the expected result when given the same input features.

### CLIP verification

I processed the reference image locally using the saved preprocessing configuration and compared the generated CLIP embedding with the reference embedding from Kaggle.

| Metric | Result |
|---|---|
| Embedding shape | (1, 512) |
| Maximum absolute difference | 3.01e-06 |
| Mean absolute difference | 5.27e-07 |
| Cosine similarity | Approximately 1.0 |
| Verification | Passed |

The generated embeddings closely matched the saved reference features.

### Complete pipeline verification

After verifying both components independently, I tested the complete inference pipeline from the original image to the final prediction.

| Metric | Expected | Local result |
|---|---|---|
| Predicted label | Real | Real |
| AI score | 0.0008172406814992428 | 0.0008172309026122093 |

The absolute difference between the expected and local classification scores was approximately 9.78e-09.

The reference inference test passed.

Small numerical differences are expected across computing environments because floating-point operations may be executed differently.

## 5. Cross-Environment Verification

After completing local inference verification, I integrated the model with FastAPI, containerized the application using Docker and deployed it on AWS EC2.

The same reference image was used to verify inference consistency across these environments.

| Environment | Predicted label | AI score |
|---|---|---:|
| Kaggle reference | Real | 0.0008172406814992428 |
| Local Windows CPU | Real | 0.0008172309026122093 |
| Local Docker environment | Real | 0.0008172281668521464 |
| AWS EC2 | Real | 0.0008172281668521464 |

All reference predictions matched the expected label and remained within the numerical tolerance used by the regression tests.

The prediction-score comparison uses NumPy's `isclose` with:

- Absolute tolerance: 1e-6
- Relative tolerance: 1e-4

The reference tests helped verify that the transition from Kaggle to the local application, Docker and AWS did not introduce unintended changes to the inference pipeline.

## 6. Reusable Inference Engine

After verifying the exported model, I implemented a reusable `ImageDetector` class in:

```text
backend/app/inference.py
```

The inference engine is responsible for:

- Loading the model and preprocessing configuration.
- Validating uploaded images.
- Applying the required preprocessing pipeline.
- Extracting CLIP image embeddings.
- Running the MLP classifier.
- Checking numerical validity.
- Returning the classification label and AI score.

Keeping inference logic separate from the API allows the same implementation to be tested independently and reused by the backend.

Further implementation details are available in [application.md](application.md).

## 7. Model Versioning

I separated the model artifacts from the application source code to make model updates and application development easier to manage independently.

The Experiment D inference bundle is versioned as `model-v1.0.0`.

The release configuration is maintained in:

```text
deploy/model-release.json
```

The model release utility verifies the archive checksum, expected files, classifier checksum and reference-image consistency before extracting the artifacts.

The retrieval command is:

```bash
python -m scripts.model_release fetch
```

The extracted artifacts are stored in `artifacts/`, which is excluded from Git.

The pretrained CLIP weights are loaded separately and cached for subsequent use.

Dataset usage conditions and model redistribution considerations are described in [dataset.md](dataset.md).

## 8. Verification Scripts

The following scripts are maintained in the `scripts/` directory.

| Script | Purpose |
|---|---|
| `verify_mlp.py` | Verify the exported MLP classifier |
| `verify_clip.py` | Compare extracted CLIP embeddings with the saved reference |
| `verify_inference.py` | Verify the complete inference pipeline |
| `verify_detector.py` | Test the reusable inference engine |
| `verify_validation.py` | Verify image input validation |
| `verify_numerical.py` | Verify rejection of invalid embeddings and classification scores |
| `predict_local.py` | Run predictions on local images |

### Running the verification tests

With the project dependencies installed and the model artifacts available, the tests can be executed from the repository root.

```bash
python -m scripts.verify_mlp
python -m scripts.verify_clip
python -m scripts.verify_inference
python -m scripts.verify_detector
python -m scripts.verify_validation
python -m scripts.verify_numerical
```

These verification scripts are also included in the GitHub Actions CI workflow.

## 9. Outcome

The exported Experiment D model successfully reproduced the reference inference results across the development and deployment environments.

Testing the individual model components before backend integration helped establish a reliable inference pipeline and provided a reference for detecting unintended changes during application development.

I also tested the model manually on several real and AI-generated images. The pipeline operated successfully, although some images were misclassified.

Inference verification establishes implementation consistency for the tested inputs. Overall classification performance is evaluated separately in [training.md](training.md).
