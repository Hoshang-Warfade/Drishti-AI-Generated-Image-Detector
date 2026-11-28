# Model Training and Evaluation

The goal of this project is to classify an image as real or AI-generated and study how well the model works on images from different generators.

## 1. Experiments

I started with a balanced subset of GenImage containing 4,000 training and 1,000 validation images. The initial dataset preparation is explained in [dataset.md](dataset.md).

### Original C3

I used a frozen CLIP ViT-B/32 backbone to extract image features and trained an MLP for binary classification.

- Training: 10,000 images (5,000 real and 5,000 AI-generated)
- Validation: 1,000 images
- Training generators: Stable Diffusion 1.4, BigGAN and VQDM

The model performed reasonably well on older generators but struggled with newer ones. On the 30-image real-world test, it correctly classified all 15 real images but detected only 4 of the 15 AI-generated images.

### Improved C3

To improve detection of modern AI-generated images, I kept the same architecture and changed the training data.

Training generators: GPT Image 1.5, Qwen Image 2512 and Stable Diffusion 3.5 Large. Real images came from the original GenImage C3 data and DIV2K.

| Split | Real | AI-generated | Total |
|---|---:|---:|---:|
| Training | 1,500 | 1,500 | 3,000 |
| Modern validation | 300 | 300 | 600 |
| FLUX OOD validation | 150 | 150 | 300 |
| Gemini test | 150 | 150 | 300 |

The model achieved 94% accuracy on modern validation data, but its AI recall on GenImage dropped to 18%. It failed to detect any BigGAN or VQDM images at the 0.5 threshold. The false-positive rate on real images in Arena was 46.86%.

Training only on modern generators improved modern-image detection but reduced performance on older generators. This led to Experiment D.

### Experiment D

I combined older and modern training data to improve performance across both distributions without changing the model architecture.

## 2. Experiment D Dataset

Before combining the datasets, I checked for exact image overlap using hashes. I found 1,100 original training records overlapping modern training and 200 overlapping modern validation. I removed these 1,300 records from the original training set.

| Source | Real | AI-generated | Total |
|---|---:|---:|---:|
| Original GenImage | 3,700 | 5,000 | 8,700 |
| Modern dataset | 1,500 | 1,500 | 3,000 |
| **Total** | **5,200** | **6,500** | **11,700** |

The original validation set contained 1,000 images and the modern validation set contained 600 images. Training and validation sets were checked for exact image overlap. Hash checks cannot detect all visually similar images.

### Sample weighting

Since the four groups (original real, original AI, modern real and modern AI) had different sizes, I assigned sample weights so that each group contributed equally to the weighted training loss.

```text
sample_weight = total_training_samples / (4 * group_size)
```

This allowed me to retain the available non-overlapping images instead of reducing the larger groups.

## 3. Model Architecture

The pretrained KerasHub CLIP ViT-B/32 backbone (`clip_vit_base_patch32`) produces a 512-dimensional image embedding. Its weights remain frozen. Only the MLP classifier was trained.

```text
512-dimensional CLIP embedding
    -> Normalization
    -> Dense(128, ReLU, L2=0.0001)
    -> Dropout(0.3)
    -> Dense(32, ReLU)
    -> Dense(1, Sigmoid)
```

The MLP contains 70,850 parameters, including the normalization state. The normalization layer was adapted using training embeddings only. Its statistics are saved with the classifier, so no separate scaler is needed.

## 4. Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Maximum epochs | 25 |
| Early stopping patience | 5 |
| Loss | Binary cross-entropy |
| Random seed | 42 |
| Decision threshold | 0.5 |

The Experiment D MLP was initialized from scratch.

### Checkpoint selection

I used balanced accuracy on both validation sets to select the model. For each epoch, I calculated the lower of the two balanced accuracy values and selected the checkpoint with the highest such value. If two checkpoints tied, I compared their mean balanced accuracy.

The best checkpoint was epoch 8.

| Metric | Original validation | Modern validation |
|---|---:|---:|
| Accuracy / balanced accuracy | 95.10% | 93.50% |
| Precision | 95.93% | 94.54% |
| AI recall | 94.20% | 92.33% |
| F1-score | 95.06% | 93.42% |
| ROC-AUC | 0.9937 | 0.9820 |
| False-positive rate | 4.00% | 5.33% |

These validation sets were used for model selection, so these are not independent test results.

## 5. Benchmark Evaluation

All three classifiers were evaluated using the same JPEG-Q90 preprocessing pipeline and a threshold of 0.5.

### Accuracy comparison

| Dataset | Original C3 | Improved C3 | Experiment D |
|---|---:|---:|---:|
| GenImage 8K | 77.88% | 58.54% | **90.66%** |
| Arena v0.1 | 48.82% | 69.77% | **72.42%** |
| FLUX OOD | 57.67% | 84.67% | **86.33%** |
| Gemini | 32.67% | **90.33%** | 82.67% |

### Experiment D results

| Dataset | AI recall | ROC-AUC | Real-image FPR |
|---|---:|---:|---:|
| GenImage 8K | 84.20% | 0.9788 | 2.88% |
| Arena | 85.36% | 0.8125 | 40.49% |
| FLUX | 90.00% | 0.9325 | 17.33% |
| Gemini | 82.67% | 0.9164 | 17.33% |

Experiment D recovered AI recall on BigGAN and VQDM to 95.80% each, GLIDE to 99.60% and SD 1.4 to 88%. However, the false-positive rate on Arena remained high, and Improved C3 performed better on Gemini.

These benchmarks had already been examined during model development, so I treat them as retrospective evaluations rather than untouched final tests.

## 6. Real-World Pilot

I collected a separate set of 30 images: 15 real photographs and 15 AI-generated images (5 each from GPT, Gemini and Microsoft).

| Metric | Original C3 | Improved C3 | Experiment D |
|---|---:|---:|---:|
| Accuracy | 63.33% | 53.33% | **73.33%** |
| AI recall | 26.67% | 53.33% | **80.00%** |
| F1-score | 42.11% | 53.33% | **75.00%** |
| Macro F1 | 57.64% | 53.33% | **73.21%** |
| ROC-AUC | 0.7333 | 0.6622 | 0.7333 |
| False-positive rate | 0.00% | 46.67% | 33.33% |
| Correct predictions | 19/30 | 16/30 | 22/30 |

Experiment D correctly classified 10 real images and 12 AI-generated images. The AI recall for GPT, Gemini and Microsoft was 60%, 80% and 100% respectively, based on five images per generator.

## 7. Final Model Selection

I selected Experiment D because it performed better across both older and modern generators and achieved the highest accuracy and macro F1 on the real-world pilot. It did not outperform Improved C3 on every benchmark.

The model still has limitations:

- Performance varies across image generators and real-image sources.
- Arena has a high real-image false-positive rate of 40.49%.
- The independent pilot contains only 30 images.
- No separate ablation isolated the effect of each Experiment D training change.
- The sigmoid output is an uncalibrated classification score, not proof of whether an image is real or AI-generated.

## 8. Inference Pipeline

The application needs to follow the same preprocessing used during evaluation:

1. Open the image using Pillow and convert it to RGB. Reject animated images.
2. Encode it as JPEG with quality 90, subsampling 0 (4:4:4), `optimize=False` and `progressive=False`.
3. Decode the JPEG using TensorFlow with three channels, cast to float32 and add a batch dimension.
4. Apply the saved CLIP image converter configuration.
5. Extract the 512-dimensional CLIP vision embedding.
6. Pass the embedding to the trained MLP with `training=False`.
7. Predict AI-generated if the score is at least 0.5; otherwise predict Real.

Label mapping: `0 = Real`, `1 = AI-generated`.

## 9. Model Export

The final model and inference files are saved in `experiment_d_inference_bundle.zip`.

```text
experiment_d_best.keras
preprocessing_reference.py
clip_converter_config.json
inference_config.json
requirements.txt
environment_versions.json
training_reference.json
reference_test/
    sample_image.png
    expected_embedding.npy
    expected_output.json
```

The `.keras` file contains the trained MLP. CLIP is loaded separately from the KerasHub preset. The reference test contains an embedding of shape `(1, 512)` and an expected AI score of `0.0008172406814992428` (Real).

The next step is to reproduce this reference result locally before integrating the model with the application.
