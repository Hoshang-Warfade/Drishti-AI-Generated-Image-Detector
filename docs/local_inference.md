# Local Inference Verification

## Objective

Verify that the exported Experiment D model reproduces the Kaggle inference results in the local environment before starting backend development.

## Local Environment

| Dependency | Version |
|---|---|
| Python | 3.13.12 |
| TensorFlow | 2.20.0 |
| Keras | 3.15.1 |
| KerasHub | 0.32.0 |
| NumPy | 2.5.4 |
| Pillow | 13.0.0 |

All tests were performed on CPU using the existing virtual environment. No dependency changes were required.

## Verification Results

| Metric | Result |
|---|---|
| MLP score difference | 4.07e-10 |
| CLIP embedding shape | (1, 512) |
| Maximum embedding difference | 3.01e-06 |
| Mean embedding difference | 5.27e-07 |
| Expected AI score | 0.0008172406814992428 |
| Local AI score | 0.0008172309026122093 |
| Expected label | Real |
| Actual label | Real |

The reference inference test passed with negligible numerical differences.

I also tested several real and AI-generated images. The inference pipeline worked successfully, although some images were misclassified.

These tests verify inference functionality and reproducibility for the reference image, not overall model accuracy.

## Verification Scripts

- `verify_mlp.py`: Verifies the saved MLP classifier.
- `verify_clip.py`: Compares local CLIP embeddings with the saved reference.
- `verify_inference.py`: Verifies the complete inference pipeline.
- `predict_local.py`: Tests predictions on local images.

The exported model artifacts are stored locally in `artifacts/` and excluded from Git.