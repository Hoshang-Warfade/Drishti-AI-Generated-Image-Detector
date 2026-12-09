# Model Training and Evaluation

## 1. Overview

The main objective of this project was to develop an image classifier that could distinguish real images from AI-generated images across different image generators.

I initially experimented with EfficientNetB0 and CLIP, investigated dataset bias and compression sensitivity, and conducted an ablation study to understand the effects of classifier architecture, dataset size and generator diversity.

These experiments led to the selection of a frozen CLIP image encoder with an MLP classifier.

The earlier experiments are documented in [experiments.md](experiments.md), and the dataset preparation process is explained in [dataset.md](dataset.md).

This document focuses on Original C3, Improved C3 and Experiment D, the final model used in Drishti.

## 2. Development of the Final Model

### Original C3

Experiment C3 was developed to improve the cross-generator performance of the initial CLIP classifier.

I replaced Logistic Regression with an MLP classifier and expanded the training dataset to include multiple image generators.

| Property | Configuration |
|---|---|
| Training images | 10,000 |
| Validation images | 1,000 |
| Training generators | SD1.4, BigGAN and VQDM |
| Feature extractor | Frozen CLIP ViT-B/32 |
| Classifier | MLP |

C3 improved detection on unseen generators compared with the initial Experiment C.

For example, accuracy on the held-out ADM dataset increased from 56.60% to 86.30%.

The model also achieved 92.33% accuracy on the broader GenImage 8K benchmark using its original preprocessing pipeline.

However, further evaluation revealed two important challenges:

- Predictions were sensitive to changes in image preprocessing.
- Detection performance was weaker on several modern image generators.

When the GenImage 8K images were processed using JPEG quality-90 standardization, accuracy decreased to 77.88%.

This motivated a more detailed investigation of preprocessing consistency and modern-generator generalization.

### Improved C3

I retained the CLIP and MLP architecture but introduced synthetic images from more recent generators.

The modern generated images were collected from the TerraVis dataset and included:

- GPT Image 1.5
- Qwen-Image-2512
- Stable Diffusion 3.5 Large

Real images were collected from GenImage and DIV2K.

| Dataset partition | Real | AI-generated | Total |
|---|---:|---:|---:|
| Training | 1,500 | 1,500 | 3,000 |
| ID validation | 300 | 300 | 600 |
| FLUX OOD validation | 150 | 150 | 300 |
| Gemini test | 150 | 150 | 300 |

The model achieved 94% accuracy on the modern in-distribution validation dataset.

Compared with Original C3, it also improved performance on FLUX, Gemini and AI Detector Arena.

However, its AI recall on GenImage 8K decreased from 58.50% to 18.00% under identical JPEG-Q90 preprocessing. At the selected threshold, it failed to detect BigGAN and VQDM images in this evaluation.

These results showed that training only on modern generators improved modern-image detection but reduced coverage of older generators.

### Experiment D

Instead of choosing between Original C3 and Improved C3, I decided to combine both training distributions.

The objective was to recover detection performance on older image generators while retaining the improvements achieved through modern-generator training.

I kept the existing model architecture unchanged and focused on:

- Combining the original and modern training datasets.
- Removing overlapping images.
- Balancing the contribution of different training groups.
- Selecting a checkpoint that performed well across both validation distributions.

Experiment D was the final training experiment.

## 3. Mixed-Distribution Training Dataset

Before combining the datasets, I performed an image fingerprint audit to identify overlapping records.

I found 1,100 original training records that overlapped with modern training and another 200 that overlapped with modern validation.

These 1,300 records were removed from the original training dataset.

### Final training distribution

| Training source | Real | AI-generated | Total |
|---|---:|---:|---:|
| Original GenImage dataset | 3,700 | 5,000 | 8,700 |
| Modern dataset | 1,500 | 1,500 | 3,000 |
| **Total** | **5,200** | **6,500** | **11,700** |

Two separate validation datasets were retained.

| Validation dataset | Images |
|---|---:|
| Original validation | 1,000 |
| Modern validation | 600 |
| Total | 1,600 |

The final training dataset was checked for exact-image overlap with both validation datasets.

### Sample weighting

The combined training dataset contained four groups with different numbers of images.

I wanted to retain the available training images without allowing the larger groups to dominate the training loss.

Instead of undersampling the larger groups, I assigned sample weights using:

```text
sample_weight = total_training_samples / (4 * group_size)
```

| Training group | Images | Sample weight |
|---|---:|---:|
| Original real | 3,700 | 0.7905 |
| Original AI-generated | 5,000 | 0.5850 |
| Modern real | 1,500 | 1.9500 |
| Modern AI-generated | 1,500 | 1.9500 |

Each group contributes an equal share of the total sample weight.

This balances both the original and modern training distributions and the real and AI-generated classes without discarding additional training images.

## 4. Model Architecture
![Drishti ML Inference Pipeline](images/ml-inference-pipeline.png)

The final model consists of a pretrained image encoder and a lightweight binary classifier.

### CLIP feature extractor

I used the KerasHub CLIP ViT-B/32 preset:

```text
clip_vit_base_patch32
```

CLIP was originally developed to learn visual and textual representations through image-text contrastive learning.

For this project, only its image encoder is used.

The encoder converts each preprocessed image into a 512-dimensional feature vector.

I kept the CLIP backbone frozen throughout classifier training. This reduced the computational requirements and allowed the extracted embeddings to be reused across experiments.

### MLP classifier

The classifier learns to distinguish real and generated images using the extracted CLIP features.

| Layer | Configuration |
|---|---|
| Input | 512-dimensional embedding |
| Normalization | Training-set feature normalization |
| Dense | 128 units, ReLU, L2 = 0.0001 |
| Dropout | 0.3 |
| Dense | 32 units, ReLU |
| Output | 1 unit, Sigmoid |

The classifier contains 70,850 parameters, including its normalization state.

The normalization layer was adapted using training embeddings only. Its statistics are saved with the classifier, so a separate scaler is not required during inference.

L2 regularization and dropout were used to reduce overfitting.

The sigmoid output provides a classification score between 0 and 1.

Only the MLP classifier was trained. The pretrained CLIP backbone was not fine-tuned.

## 5. Feature Extraction

I standardized the image preprocessing pipeline before extracting the Experiment D embeddings.

The pipeline uses RGB conversion, JPEG quality-90 encoding with 4:4:4 chroma subsampling, and the pretrained CLIP image converter.

The earlier modern-generator experiment had already produced compatible CLIP embeddings.

Rather than extracting them again, I reused the saved embeddings after verifying their:

- Image fingerprints and manifest alignment.
- Class labels.
- Embedding dimensions.
- Numerical validity.
- Preprocessing configuration.

The remaining original-domain images were processed using the same pipeline.

The final feature matrices had the following dimensions:

| Dataset | Embedding shape |
|---|---|
| Combined training | (11700, 512) |
| Original validation | (1000, 512) |
| Modern validation | (600, 512) |

The extracted embeddings, labels and training weights were saved as NumPy arrays.

This allowed the MLP to be trained directly on the extracted features without repeatedly executing the CLIP backbone.

## 6. Training Configuration

The Experiment D MLP was initialized from scratch and trained using TensorFlow and Keras on Kaggle.

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Binary cross-entropy |
| Batch size | 64 |
| Maximum epochs | 25 |
| Early stopping patience | 5 |
| Random seed | 42 |
| Classification threshold | 0.5 |
| Sample weighting | Domain and class balanced |

### Checkpoint selection

Since Experiment D was intended to work across both older and modern image distributions, selecting a checkpoint using only one validation dataset could favor one distribution over the other.

I calculated balanced accuracy separately on both validation datasets after every training epoch.

Balanced accuracy is the average of the recall values for the real and AI-generated classes.

The checkpoint selection score was calculated as:

```python
selection_score = min(
    original_balanced_accuracy,
    modern_balanced_accuracy
)
```

The checkpoint with the highest selection score was retained.

If two checkpoints achieved the same minimum balanced accuracy, their mean balanced accuracy was compared.

Early stopping was applied after five consecutive epochs without improvement.

The best checkpoint was selected at epoch 8.

## 7. Validation Results

The selected Experiment D checkpoint achieved the following results:

| Metric | Original validation | Modern validation |
|---|---:|---:|
| Accuracy | 95.10% | 93.50% |
| Balanced accuracy | 95.10% | 93.50% |
| Precision | 95.93% | 94.54% |
| AI recall | 94.20% | 92.33% |
| F1-score | 95.06% | 93.42% |
| ROC-AUC | 0.9937 | 0.9820 |
| False-positive rate | 4.00% | 5.33% |

The minimum balanced accuracy was 93.50%, and the mean balanced accuracy was 94.30%.

These results showed that the selected checkpoint maintained strong classification performance across both development distributions.

Since both validation datasets were used for checkpoint selection, their results are not treated as independent test performance.

## 8. Benchmark Evaluation

I compared Original C3, Improved C3 and Experiment D on four evaluation datasets.

To maintain a consistent comparison, all three classifiers received embeddings generated using the same JPEG-Q90 preprocessing pipeline.

The classification threshold was fixed at 0.5.

### Accuracy comparison

| Dataset | Original C3 | Improved C3 | Experiment D |
|---|---:|---:|---:|
| GenImage 8K | 77.88% | 58.54% | **90.66%** |
| AI Detector Arena v0.1 | 48.82% | 69.77% | **72.42%** |
| FLUX OOD | 57.67% | 84.67% | **86.33%** |
| Gemini | 32.67% | **90.33%** | 82.67% |

Experiment D achieved the highest accuracy on three of the four evaluated benchmarks.

### GenImage 8K

| Metric | Original C3 | Improved C3 | Experiment D |
|---|---:|---:|---:|
| Accuracy | 77.88% | 58.54% | **90.66%** |
| AI recall | 58.50% | 18.00% | **84.20%** |
| ROC-AUC | 0.9073 | 0.7366 | **0.9788** |
| False-positive rate | 2.75% | 0.92% | 2.88% |

Experiment D produced 1,023 additional correct predictions compared with Original C3 on the same 8,000 images.

It also improved AI recall across all eight GenImage generator groups compared with Original C3.

Several important generator-specific results were:

| Generator | Experiment D AI recall |
|---|---:|
| BigGAN | 95.80% |
| VQDM | 95.80% |
| GLIDE | 99.60% |
| Stable Diffusion 1.4 | 88.00% |

These results showed that mixed-distribution training recovered much of the older-generator detection performance lost during Improved C3 development.

### AI Detector Arena

Experiment D achieved 72.42% accuracy and a ROC-AUC of 0.8125 on AI Detector Arena.

Compared with Improved C3:

- Accuracy increased from 69.77% to 72.42%.
- The real-image false-positive rate decreased from 46.86% to 40.49%.
- AI recall decreased slightly from 86.44% to 85.36%.

The false-positive rate improved across all six real-image categories compared with Improved C3.

However, unfamiliar real-image distributions remained challenging for the classifier.

### Modern-generator evaluation

Experiment D achieved 86.33% accuracy on FLUX and 82.67% accuracy on Gemini.

It performed slightly better than Improved C3 on FLUX, while Improved C3 retained higher accuracy on Gemini.

This demonstrated a trade-off between modern-generator specialization and broader generator coverage.

### Experiment D evaluation summary

| Dataset | AI recall | ROC-AUC | Real-image FPR |
|---|---:|---:|---:|
| GenImage 8K | 84.20% | 0.9788 | 2.88% |
| AI Detector Arena | 85.36% | 0.8125 | 40.49% |
| FLUX | 90.00% | 0.9325 | 17.33% |
| Gemini | 82.67% | 0.9164 | 17.33% |

AI recall represents the proportion of generated images correctly detected by the classifier.

The false-positive rate (FPR) represents the proportion of real images incorrectly classified as AI-generated.

These benchmark datasets had already been examined during earlier model-development stages. Their results are therefore treated as retrospective evaluations.

## 9. Real-World Pilot

In addition to benchmark evaluation, I prepared a separate collection of 30 images to compare the three classifiers in a small practical setting.

| Image source | Images |
|---|---:|
| Real photographs captured using a mobile phone | 15 |
| GPT-generated images | 5 |
| Gemini-generated images | 5 |
| Microsoft-generated images | 5 |
| Total | 30 |

These images were not used for model training or validation.

All three saved classifiers were evaluated on the same extracted image embeddings without additional training.

### Model comparison

| Metric | Original C3 | Improved C3 | Experiment D |
|---|---:|---:|---:|
| Accuracy | 63.33% | 53.33% | **73.33%** |
| Precision | 100.00% | 53.33% | 70.59% |
| AI recall | 26.67% | 53.33% | **80.00%** |
| F1-score | 42.11% | 53.33% | **75.00%** |
| Macro F1 | 57.64% | 53.33% | **73.21%** |
| ROC-AUC | 0.7333 | 0.6622 | 0.7333 |
| False-positive rate | 0.00% | 46.67% | 33.33% |
| Correct predictions | 19/30 | 16/30 | **22/30** |

Experiment D improved accuracy by 10 percentage points compared with Original C3 and 20 percentage points compared with Improved C3.

It also achieved the highest AI recall and macro F1-score among the three models.

### Experiment D confusion matrix

| Actual / Predicted | Real | AI-generated |
|---|---:|---:|
| Real | 10 | 5 |
| AI-generated | 3 | 12 |

The model correctly classified 10 real photographs and 12 AI-generated images.

### Generator-specific detection

| Generator | Correct detections | AI recall |
|---|---:|---:|
| GPT | 3/5 | 60% |
| Gemini | 4/5 | 80% |
| Microsoft | 5/5 | 100% |

The results supported the selection of Experiment D by providing an additional comparison outside the existing benchmark collections.

Since this evaluation contains only 30 images, it is treated as a small-scale practical test rather than a general estimate of real-world accuracy.

## 10. Final Model Selection

I selected Experiment D as the final model for Drishti.

The decision was based on its overall performance rather than its highest individual benchmark score.

The main reasons were:

- Improved coverage of older image generators.
- Competitive performance on modern generators.
- Highest accuracy on three of the four benchmark datasets.
- Highest accuracy and macro F1-score on the separate real-world pilot.
- Strong validation performance across both training distributions.
- The same lightweight classifier architecture used in earlier experiments.

Although Improved C3 performed better on Gemini, Experiment D offered a better overall balance across the evaluated distributions.

It also retained the existing CLIP feature extraction and inference architecture, making it suitable for integration into the application without increasing model complexity.

## 11. Final Inference Pipeline

The deployed application uses the same preprocessing configuration established during Experiment D development.

The inference process is:

1. Validate and decode the uploaded image using Pillow.
2. Convert the image to RGB.
3. Encode the image as JPEG using quality 90 and 4:4:4 chroma subsampling.
4. Decode the JPEG using TensorFlow with three channels.
5. Cast the image to float32 and add a batch dimension.
6. Apply the saved CLIP image converter to produce a 224 x 224 model input.
7. Extract the 512-dimensional CLIP image embedding.
8. Pass the embedding to the trained MLP in inference mode.
9. Apply the classification threshold and return the result.

### JPEG configuration

| Parameter | Value |
|---|---|
| Quality | 90 |
| Subsampling | 0 (4:4:4) |
| Optimize | False |
| Progressive | False |

Using a consistent preprocessing pipeline helps avoid unintended differences between model development and application inference.

### Classification rule

```python
label = "AI-generated" if ai_score >= 0.5 else "Real"
```

The label mapping is:

| Class ID | Label |
|---|---|
| 0 | Real |
| 1 | AI-generated |

The application returns the predicted label and the AI classification score.

The score is the sigmoid output of the classifier and is not a calibrated probability of image authenticity.

Selective classification was investigated during the earlier C3 experiments, but the final application uses a binary decision threshold of 0.5.

## 12. Model Export and Reproducibility

After selecting Experiment D, I exported the trained classifier and the configuration required to reproduce its inference pipeline.

The original inference bundle contains:

```text
experiment_d_inference_bundle.zip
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

The `.keras` file contains the trained MLP classifier and its normalization state.

The pretrained CLIP backbone is loaded separately using the KerasHub preset. The complete pretrained backbone and training datasets are not included in the inference bundle.

### Reference inference verification

I preserved a reference image, its expected embedding and classification result to verify the exported model across different environments.

| Environment | Predicted label | AI score |
|---|---|---:|
| Kaggle | Real | 0.0008172406814992428 |
| Local CPU | Real | 0.0008172309026122093 |
| AWS EC2 | Real | 0.0008172281668521464 |

The reference prediction was reproduced within the defined numerical tolerance.

This helped verify that the application was using the expected model and preprocessing configuration before and after deployment.

Further details are available in [local_inference.md](local_inference.md).

The inference bundle is versioned as `model-v1.0.0`, with its release information and SHA-256 checksums recorded in `deploy/model-release.json`.

Model versioning allows the classifier to be managed independently of application source-code changes.

Dataset usage conditions and model redistribution considerations are documented in [dataset.md](dataset.md).

## 13. Research Findings

The experiments provided several useful findings:

- Pretrained CLIP representations provided a strong foundation for image classification.
- Classifier architecture and generator diversity influenced cross-generator performance.
- Image encoding and preprocessing could significantly affect classification results.
- Training exclusively on modern generators reduced detection performance on several older generators.
- Mixed-distribution training improved overall performance without changing the model architecture.
- Sample weighting allowed the available training images to be retained while balancing the training objective.
- Separate validation distributions helped select a checkpoint that performed consistently across older and modern image sources.

These findings guided the development of the final classifier used in Drishti.

## 14. Limitations and Future Improvements

Although Experiment D improved the overall balance of the detector, its performance still varies across image generators and real-image sources.

The relatively high false-positive rate on AI Detector Arena shows that unfamiliar real photographs remain challenging. The separate 30-image pilot also provides only limited evidence of practical generalization.

Additionally, the individual contributions of each Experiment D training change were not isolated through a separate ablation study.

Future improvements could include:

- Broader training data covering more image generators and real-image sources.
- Larger independent evaluation datasets.
- Further investigation of false-positive errors.
- Score calibration and uncertainty-aware classification.

Drishti is an experimental image detection system. Its predictions should be used as an additional indication of possible AI generation, not as definitive proof of an image's origin.

## 15. Research Notebooks

| Kaggle notebook | Purpose |
|---|---|
| Experiment C3 - Multi-Generator CLIP with MLP Head | Original C3 development |
| C3 - Failure Analysis and Robustness Investigation | Preprocessing analysis and Improved C3 development |
| Final C3 - All-Generator Evaluation and Selective | Broader evaluation and selective classification |
| EXP_D_Mixed_Distribution_CLIP_MLP | Final mixed-distribution training, evaluation and model export |

Earlier model-development notebooks are listed in [experiments.md](experiments.md).

## 16. References

1. Radford, A., Kim, J. W., Hallacy, C., et al. (2021).
   Learning Transferable Visual Models From Natural Language Supervision.
   International Conference on Machine Learning.

   https://proceedings.mlr.press/v139/radford21a.html

2. OpenAI CLIP.

   https://github.com/openai/CLIP

3. KerasHub.

   https://keras.io/keras_hub/

4. Dataset sources, original researchers and usage conditions are listed in [dataset.md](dataset.md).
