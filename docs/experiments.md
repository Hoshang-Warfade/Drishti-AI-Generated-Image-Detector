# Model Experiments and Ablation Study

## 1. Overview

Before selecting the final model for Drishti, I experimented with different pretrained feature extractors, classification heads, training distributions and image preprocessing techniques.

The main objective was to understand which approaches performed well on both familiar and unseen image generators.

All experiments were conducted using Kaggle.

![Drishti Model Development Journey](images/model-development-journey.png)

## 2. Initial Model Experiments

I started by comparing EfficientNetB0 and CLIP as pretrained feature extractors for binary image classification.

### Experimental configurations

| Experiment | Feature extractor | Classifier | Training generators |
|---|---|---|---|
| A | EfficientNetB0 | Dense sigmoid head | SD1.4 |
| B | EfficientNetB0 | Dense sigmoid head | SD1.4, BigGAN, VQDM |
| C | CLIP ViT-B/32 | Logistic Regression | SD1.4 |

Each experiment used 4,000 training images and 1,000 validation images.

The pretrained feature extractors remained frozen during training.

Experiment A established a single-generator baseline. Experiment B investigated whether training on multiple generators could improve generalization. Experiment C explored whether CLIP visual representations provided better features for image classification.

Experiments A and C used the same training and validation images, allowing a direct comparison between the two approaches.

### Validation results

All results were measured using a classification threshold of 0.5.

| Metric | Experiment A | Experiment B | Experiment C |
|---|---:|---:|---:|
| Accuracy | 81.40% | 73.30% | **96.40%** |
| Macro F1 | 0.8136 | 0.7325 | **0.9640** |
| ROC-AUC | 0.8967 | 0.8141 | **0.9943** |
| False-positive rate | 23.40% | 22.20% | **3.60%** |
| False-negative rate | 13.80% | 31.20% | **3.60%** |

Experiment C performed better than Experiment A on the shared SD1.4 validation dataset.

Experiment B used a different validation distribution, so its validation accuracy alone was not sufficient to determine whether multi-generator training improved generalization.

## 3. Dataset Bias Investigation

The high validation accuracy of Experiment C motivated me to inspect the dataset more closely.

During the dataset audit, I observed that:

- Real images had varying original dimensions and JPEG file extensions.
- Generated images had a fixed resolution of 512 x 512 and PNG file extensions.
- These recorded characteristics could perfectly separate the two classes in the inspected dataset splits.

This raised the possibility that the classifier was learning dataset-specific patterns in addition to useful visual features.

### JPEG recompression test

I evaluated Experiment C on the same validation images after JPEG quality-90 recompression, without retraining the classifier.

| Metric | Original images | JPEG Q90 images |
|---|---:|---:|
| Accuracy | 96.40% | 80.70% |
| ROC-AUC | 0.9943 | 0.9742 |
| False-negative rate | 3.60% | 37.60% |

Accuracy decreased by 15.7 percentage points after recompression.

Although the model still retained useful ranking performance, its classification behavior changed significantly at the fixed threshold.

This experiment showed why high validation accuracy was not enough to establish reliable detection performance.

## 4. Controlled Preprocessing Experiments

I introduced three additional experiments to investigate whether more consistent image preprocessing and compression augmentation could improve robustness.

The original model architectures were retained.

| Experiment | Original experiment |
|---|---|
| A2 | A |
| B2 | B |
| C2 | C |

The revised preprocessing included:

- RGB image conversion.
- Center cropping.
- Bicubic resizing to 224 x 224.
- Randomized JPEG compression during training, with quality values between 65 and 95.

The purpose was to reduce the influence of differences in image geometry and encoding.

### Validation comparison

The following results use the default classification threshold of 0.5.

| Experiment | Original model validation | Revised model validation | Revised model JPEG Q90 |
|---|---:|---:|---:|
| A / A2 | 81.40% | 76.10% | 77.30% |
| B / B2 | 73.30% | 68.80% | 69.30% |
| C / C2 | 96.40% | 88.30% | 90.70% |

Experiment C2 improved JPEG-Q90 validation accuracy from 80.70% to 90.70% compared with Experiment C.

However, its accuracy on the standard validation dataset decreased.

I also investigated classification thresholds selected using validation predictions. The selected thresholds maximized balanced accuracy rather than relying only on the default threshold.

These experiments helped me understand the trade-off between standard validation performance and robustness to image-processing changes.

## 5. Held-Out Evaluation

I evaluated the six trained classifiers on balanced datasets containing images from three generators.

| Test dataset | Real images | AI-generated images |
|---|---:|---:|
| Stable Diffusion 1.4 | 500 | 500 |
| ADM | 500 | 500 |
| Midjourney | 500 | 500 |

Stable Diffusion 1.4 was represented in training, while ADM and Midjourney were unseen generators.

The three test sets shared the same 500 real images. Therefore, they contained 3,000 evaluation records representing 2,000 distinct image files.

The classifiers were evaluated without retraining or selecting thresholds using the held-out results.

### Test accuracy

| Experiment | SD1.4 | ADM | Midjourney |
|---|---:|---:|---:|
| A | 80.90% | 49.80% | 65.20% |
| B | 71.20% | **62.10%** | 60.40% |
| C | **96.00%** | 56.60% | **85.60%** |
| A2 | 78.10% | 46.70% | 63.30% |
| B2 | 63.80% | 53.00% | 56.80% |
| C2 | 90.30% | 52.70% | 84.70% |

All accuracy results use a threshold of 0.5.

### ROC-AUC comparison

| Experiment | SD1.4 | ADM | Midjourney |
|---|---:|---:|---:|
| A | 0.9084 | 0.5398 | 0.7347 |
| B | 0.8019 | 0.7004 | 0.6723 |
| C | **0.9956** | **0.7513** | **0.9564** |
| A2 | 0.8787 | 0.4574 | 0.6899 |
| B2 | 0.7094 | 0.5496 | 0.6079 |
| C2 | 0.9848 | 0.5448 | 0.9330 |

Experiment C achieved the highest ROC-AUC across all three test datasets.

However, it missed 81.8% of ADM-generated images at the default classification threshold.

The controlled preprocessing variants did not consistently improve performance on unseen generators.

Based on these results, I retained CLIP as the feature extractor for further experiments.

## 6. Experiment C3 — Multi-Generator CLIP with MLP

Experiment C3 was developed to address the weak cross-generator performance observed in Experiment C.

I made two major changes:

1. Replaced Logistic Regression with an MLP classifier.
2. Expanded the training dataset to include images from multiple generators.

### Dataset and architecture

| Property | Configuration |
|---|---|
| Training images | 10,000 |
| Validation images | 1,000 |
| Training generators | SD1.4, BigGAN, VQDM |
| Feature extractor | Frozen CLIP ViT-B/32 |
| Embedding size | 512 |
| Classifier | MLP |

The model was trained for eight epochs, with the best validation-loss checkpoint obtained at epoch 3.

The selected checkpoint achieved 95.90% validation accuracy and a ROC-AUC of approximately 0.9928.

### Comparison with Experiment C

| Test dataset | Experiment C | Experiment C3 |
|---|---:|---:|
| SD1.4 | 96.00% | 95.70% |
| ADM | 56.60% | 86.30% |
| Midjourney | 85.60% | 86.10% |

C3 improved ADM accuracy by 29.7 percentage points while maintaining similar performance on SD1.4 and Midjourney.

ADM ROC-AUC increased from 0.7513 to 0.9605, while its false-negative rate decreased from 81.8% to 22.2%.

Since C3 changed both the classifier architecture and training dataset, I wanted to investigate their contributions separately.

## 7. CLIP Ablation Study

I conducted three additional experiments to study the effects of classifier architecture, training dataset size and generator diversity.

All experiments used frozen CLIP ViT-B/32 image embeddings.

### Experimental configurations

| Experiment | Training images | Training generators | Classifier |
|---|---:|---|---|
| C | 4,000 | SD1.4 | Logistic Regression |
| C3 | 10,000 | SD1.4, BigGAN, VQDM | MLP |
| C4 | 4,000 | SD1.4 | MLP |
| C5 | 4,000 | SD1.4, BigGAN, VQDM | MLP |
| C6 | 10,000 | SD1.4 | MLP |

### Evaluation results

| Experiment | SD1.4 | ADM | Midjourney |
|---|---:|---:|---:|
| C | 96.00% | 56.60% | 85.60% |
| C3 | 95.70% | 86.30% | 86.10% |
| C4 | **97.10%** | 64.10% | **92.80%** |
| C5 | 95.00% | **86.80%** | 87.90% |
| C6 | 96.90% | 61.60% | 92.50% |

All results use a classification threshold of 0.5.

### Effect of classifier architecture: C vs C4

Replacing Logistic Regression with an MLP improved the measured accuracy and ROC-AUC across all three test datasets.

This comparison reused the original CLIP training and validation embeddings.

The results supported the use of an MLP classifier for further development.

### Effect of dataset size: C4 vs C6

Increasing the single-generator training dataset from 4,000 to 10,000 images did not improve the measured accuracy or ROC-AUC across the three test distributions.

This showed that collecting more images from the same generator did not necessarily improve generalization.

### Effect of multi-generator dataset size: C5 vs C3

Increasing the multi-generator dataset from 4,000 to 10,000 images produced mixed results.

C3 achieved higher SD1.4 accuracy and lower false-positive rates, while C5 achieved slightly higher ADM and Midjourney accuracy at the default threshold.

### Effect of generator diversity: C3 vs C6

Both experiments used 10,000 training images and an MLP classifier.

C3 used multiple training generators, whereas C6 used only SD1.4.

ADM accuracy increased from 61.60% with C6 to 86.30% with C3. However, C6 performed better on Midjourney.

The results suggested that generator diversity was particularly useful for improving detection on certain unseen generators.

### Ablation study findings

The experiments showed that increasing dataset size alone did not guarantee better performance.

Classifier architecture and the composition of the training data both influenced the results.

I retained C3 as the candidate for broader evaluation because it performed well across the evaluated generators, particularly ADM.

These comparisons used a single primary random seed, and some experiments differed in training-image composition and validation distributions. They provide useful experimental evidence but do not perfectly isolate the causal effect of every change.

## 8. Eight-Generator Evaluation

After the ablation study, I evaluated C3 on a larger GenImage dataset covering all eight generator groups.

The evaluation dataset contained 8,000 images.

Each generator group contained 500 real and 500 AI-generated images.

The evaluated generators were:

- Stable Diffusion 1.4
- Stable Diffusion 1.5
- BigGAN
- VQDM
- ADM
- Midjourney
- GLIDE
- Wukong

Image hashes and recorded source identities were used to exclude known overlaps with previously collected development and evaluation images.

### Binary classification results

Using the original C3 preprocessing pipeline, the recorded overall accuracy at threshold 0.5 was 92.33%.

The mean accuracy was:

| Generator group | Mean accuracy |
|---|---:|
| Generators represented in training | 95.73% |
| Generators not represented in training | 90.28% |

The model performed particularly well on BigGAN, GLIDE, SD1.4, SD1.5 and VQDM.

ADM, Midjourney and Wukong remained comparatively challenging.

## 9. Selective Classification

I also explored whether the detector could reduce incorrect definite predictions by abstaining when its classification score fell within an uncertain range.

Instead of using a single threshold, I selected two thresholds using the original C3 development-validation dataset.

| Parameter | Value |
|---|---:|
| Lower threshold | 0.02103625 |
| Upper threshold | 0.96042377 |
| Minimum validation class-wise coverage | 80% |

The decision policy was:

- Score below the lower threshold: Real.
- Score between the thresholds: Can't Say.
- Score at or above the upper threshold: AI-generated.

The thresholds were selected by minimizing balanced selective error while maintaining the required validation coverage.

### GenImage 8K evaluation

| Decision policy | Accuracy | Coverage |
|---|---:|---:|
| Default binary threshold | 92.33% | 100% |
| Validation-tuned binary threshold | 92.03% | 100% |
| Selective classification | 97.89% | 78.75% |

Coverage represents the percentage of images for which the model returned a definite prediction.

Selective classification achieved higher accuracy among accepted predictions by abstaining on 21.25% of the evaluation images.

The selective false-positive rate was 1.21%, and the selective false-negative rate was 3.07%.

However, some generated images still received confidently incorrect predictions.

This experiment helped me understand the trade-off between classification accuracy and prediction coverage.

Selective classification was explored during C3 research. It is not part of the final Experiment D application, which uses a binary decision threshold of 0.5.

## 10. Moving Beyond GenImage

The broader GenImage evaluation showed encouraging results, but I wanted to investigate how the model performed on more recent image generators and unfamiliar real-image sources.

Further experiments revealed that C3 was sensitive to image preprocessing and performed poorly on several modern-generator distributions.

In particular, its GenImage 8K accuracy decreased from approximately 92.33% under the historical preprocessing pipeline to 77.88% under JPEG-Q90 standardization.

This motivated a more detailed failure analysis and the preparation of a modern-generator dataset using TerraVis, GenImage and DIV2K.

The subsequent Improved C3 and Experiment D experiments are documented in [training.md](training.md).

## 11. Key Findings

The initial experiments and ablation study helped establish the direction of the final model.

- CLIP provided stronger features than the EfficientNetB0 baseline on the shared evaluation data.
- Dataset-specific characteristics and image compression influenced classification performance.
- An MLP improved the measured results compared with Logistic Regression using the original CLIP features.
- Increasing generator diversity helped improve generalization on certain unseen generators.
- Increasing dataset size alone did not guarantee better performance.
- Selective classification demonstrated a useful trade-off between accuracy and coverage.
- Strong performance on familiar benchmarks did not necessarily transfer to modern image generators.

These findings guided the development of the final mixed-distribution model used in Drishti.

## 12. Research Notebooks

The following Kaggle notebooks contain the experimental implementations and recorded findings.

| Notebook | Purpose |
|---|---|
| GenImage Evaluation and Multigen-Preparation | Dataset construction and integrity checks |
| AI Image Detector Model Training | Experiments A, B and C |
| Controlled Preprocessing & Robustness Experiments | Experiments A2, B2 and C2 |
| AI Image Detector - Final Held-Out Evaluation | Comparison of six trained classifiers |
| Dataset Preparation - GenImage Multi-Generator C3 | C3 dataset preparation |
| Experiment C3 - Multi-Generator CLIP with MLP Head | C3 training and evaluation |
| CLIP Ablation Study - Experiments C4, C5 and C6 | Classifier, dataset size and diversity analysis |
| Final C3 - All-Generator Evaluation and Selective | Broader evaluation and selective classification |

The historical test datasets were examined during successive development stages. Results from repeated evaluations are therefore treated as exploratory comparisons rather than independent estimates of final model performance.

## 13. References

1. Tan, M., and Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. International Conference on Machine Learning.

   https://proceedings.mlr.press/v97/tan19a.html

2. Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. International Conference on Machine Learning.

   https://proceedings.mlr.press/v139/radford21a.html

3. Zhu, M., et al. (2023). GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image.

   https://arxiv.org/abs/2306.08571

Additional dataset sources and acknowledgements are available in [dataset.md](dataset.md).
