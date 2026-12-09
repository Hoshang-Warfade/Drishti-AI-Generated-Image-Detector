# Dataset Preparation

## 1. Overview

The main objective of dataset preparation was to build an image classifier that could recognize AI-generated images from different generators.

I started with a small, balanced subset of GenImage and gradually expanded the training data based on the results of successive experiments. The final dataset combines images from older and modern generators along with real images from different sources.

All dataset preparation was carried out using Kaggle.

## 2. Dataset Sources

### GenImage

GenImage is a large-scale benchmark developed for AI-generated image detection. It contains real images and generated images from multiple image-generation models.

- Authors: Mingjian Zhu, Hanting Chen, Qiangyu Yan, Xudong Huang, Guanyu Lin, Wei Li, Zhijun Tu, Hailin Hu, Jie Hu and Yunhe Wang.
- Research organization: Huawei Noah's Ark Lab.
- Official repository: https://github.com/GenImage-Dataset/GenImage
- Research paper: https://arxiv.org/abs/2306.08571
- Community-hosted conversion: https://huggingface.co/datasets/nebula/GenImage-arrow

I selected GenImage because its generator-specific subsets allowed me to evaluate both same-generator and cross-generator classification performance.

The complete dataset was too large for the available storage and computing resources. I therefore used the community-hosted Hugging Face conversion, which allowed me to collect selected images through streaming.

### TerraVis

TerraVis is a research dataset developed to evaluate the visual consistency of AI-generated images with real-world knowledge.

- Authors: Shuai Fu, Jing Gu, Jian Zhou, Zicheng Duan, Gengze Zhou and Qi Wu.
- Official repository: https://github.com/ShyFoo/TerraVis
- Dataset: https://huggingface.co/datasets/ShyFoo/TerraVis-Annotations
- Research paper: https://arxiv.org/abs/2610.02959

The dataset contains 4,500 synthetic images generated from 900 prompts using five modern image generators.

I used a subset of these images to improve the detector's coverage of modern image-generation models.

### DIV2K

DIV2K contains high-resolution images originally collected for image super-resolution research.

The dataset was developed by Radu Timofte, Eirikur Agustsson, Shuhang Gu, Jiqing Wu, Andrey Ignatov and Luc Van Gool.

- Official website: https://data.vision.ee.ethz.ch/cvl/DIV2K/

I used DIV2K to introduce an additional real-image source instead of relying entirely on GenImage for real photographs.

### AI Detector Arena

AI Detector Arena is an independent benchmark for evaluating AI-generated image detectors.

- Maintainer: AI Detector Arena
- Benchmark version: v0.1
- Repository: https://github.com/AI-Detect-Arena/benchmark-dataset
- Dataset: https://huggingface.co/datasets/aidetectarena/ai-image-detector-benchmark
- DOI: https://doi.org/10.5281/zenodo.18620634

I used this benchmark for evaluation only, not for training.

It provided a broader collection of real and generated images for comparing the classifiers.

## 3. Initial Single-Generator Dataset

I started with the Stable Diffusion 1.4 configuration of GenImage to establish a controlled baseline.

### Streaming access

The dataset was accessed using the Hugging Face datasets library.

```python
from datasets import load_dataset

train_stream = load_dataset(
    "nebula/GenImage-arrow",
    "sd14-train",
    split="train",
    streaming=True
)
```

The inspected source configuration contained 323,997 records distributed across 189 Arrow shards.

Instead of downloading the entire configuration, I collected a balanced subset of 5,000 images.

### Dataset distribution

| Split | Real | AI-generated | Total |
|---|---:|---:|---:|
| Training | 2,000 | 2,000 | 4,000 |
| Validation | 500 | 500 | 1,000 |
| Total | 2,500 | 2,500 | 5,000 |

Both subsets were collected from the published training configuration. The published test configuration was kept separate.

This dataset was used for the initial single-generator experiments, including Experiments A and C.

### Sampling procedure

I used a fixed random seed of 42 and a streaming shuffle buffer of 256 records.

Images were assigned to training and validation using an initial 80:20 selection ratio. Class-specific counters ensured that the required number of real and generated images was collected for each split.

Before collecting the complete subset, I tested the streaming, sampling and image-saving procedures using smaller samples.

### Duplicate prevention

For each selected image, I calculated an MD5 hash from its original encoded bytes and compared it with the hash supplied by the source dataset.

A shared collection of accepted hashes prevented the same encoded image from being selected more than once across training and validation.

The original image bytes were preserved during collection.

## 4. Dataset Organization

The initial dataset was organized as follows:

```text
genimage_sd14_v1/
├── train/
│   ├── real/
│   └── fake/
├── val/
│   ├── real/
│   └── fake/
├── train_manifest.csv
└── val_manifest.csv
```

Each manifest recorded the following information:

| Field | Description |
|---|---|
| `original_path` | Original source image path |
| `local_path` | Relative path within the prepared dataset |
| `split` | Training or validation |
| `label` | Binary class label |
| `generator` | Generator identifier |
| `md5` | Image hash |
| `width` | Original image width |
| `height` | Original image height |

Using relative paths allowed me to reuse the datasets across different Kaggle notebooks.

The prepared dataset passed checks for image counts, class balance, missing files, missing metadata, duplicate hashes and ZIP archive integrity.

The dataset was preserved privately on Kaggle.

[GenImage SD1.4 - Balanced 5K Subset](https://www.kaggle.com/datasets/hoshangwarfade/genimage-sd14-balanced-5k-subset)

## 5. Initial Multi-Generator Dataset

Experiment B was introduced to investigate whether training on multiple image generators could improve generalization.

I retained the original real-image subsets and changed the generated-image distribution to include Stable Diffusion 1.4, BigGAN and VQDM.

| Image source | Training | Validation |
|---|---:|---:|
| Real images | 2,000 | 500 |
| Stable Diffusion 1.4 | 667 | 167 |
| BigGAN | 667 | 167 |
| VQDM | 666 | 166 |
| Total | 4,000 | 1,000 |

Keeping the dataset size unchanged allowed me to investigate the effect of introducing generator diversity without increasing the total number of training images.

The training and validation manifests passed exact-duplicate and cross-split overlap checks.

## 6. Held-Out Evaluation Datasets

To evaluate generalization, I prepared three balanced evaluation datasets from the published GenImage test configurations.

| Evaluation dataset | Real | AI-generated | Total |
|---|---:|---:|---:|
| Stable Diffusion 1.4 | 500 | 500 | 1,000 |
| ADM | 500 | 500 | 1,000 |
| Midjourney | 500 | 500 | 1,000 |

Stable Diffusion 1.4 was represented in the training data, while ADM and Midjourney were unseen generators.

The three evaluation datasets shared the same pool of 500 real images. This resulted in 3,000 evaluation records representing 2,000 distinct image files.

Using the same real-image pool helped keep the real-image distribution consistent when comparing performance across generators.

The evaluation images were protected from subsequent training-data collection through hash-based exclusion checks.

These datasets were used to compare the initial six models and the later CLIP-based experiments.

Detailed results are available in [experiments.md](experiments.md).

## 7. Original C3 Dataset

Based on the initial evaluation results, I prepared a larger multi-generator dataset for Experiment C3.

The objective was to improve cross-generator detection by combining a larger training dataset with an MLP classifier.

### Training distribution

| Source configuration | Real | AI-generated | Total |
|---|---:|---:|---:|
| Stable Diffusion 1.4 | 1,667 | 1,667 | 3,334 |
| BigGAN | 1,667 | 1,667 | 3,334 |
| VQDM | 1,666 | 1,666 | 3,332 |
| Total | 5,000 | 5,000 | 10,000 |

### Validation distribution

| Source configuration | Real | AI-generated | Total |
|---|---:|---:|---:|
| Stable Diffusion 1.4 | 167 | 167 | 334 |
| BigGAN | 167 | 167 | 334 |
| VQDM | 166 | 166 | 332 |
| Total | 500 | 500 | 1,000 |

The generated images were distributed approximately equally across the three generators.

### Collection and integrity checks

I collected each generator group separately using Hugging Face streaming.

The collection process excluded protected evaluation images, previously reserved validation images and duplicate image identities.

After collection, I verified all 11,000 saved images.

| Verification | Result |
|---|---:|
| Training images | 10,000 |
| Validation images | 1,000 |
| Duplicate hashes | 0 |
| Duplicate source paths | 0 |
| Protected hash overlaps | 0 |
| Protected source-path overlaps | 0 |
| Missing image files | 0 |
| MD5 mismatches | 0 |
| Images failing Pillow integrity verification | 0 |

The completed dataset was preserved as a private Kaggle Dataset.

[GenImage C3 Multi-Generator 11K](https://www.kaggle.com/datasets/hoshangwarfade/genimage-c3-multigen-11k-v1)

### Ablation datasets

Additional training configurations were used to study the effects of dataset size and generator diversity.

| Experiment | Training images | Generated-image sources |
|---|---:|---|
| C4 | 4,000 | SD1.4 |
| C5 | 4,000 | SD1.4, BigGAN, VQDM |
| C6 | 10,000 | SD1.4 |

These experiments are discussed in [experiments.md](experiments.md).

## 8. Modern Multi-Generator Dataset

Although Original C3 performed well on several older generators, further evaluation showed that its detection performance on modern generated images needed improvement.

I prepared a new dataset using synthetic images from TerraVis and real images from GenImage and DIV2K.

### TerraVis source distribution

The original TerraVis dataset contains:

| Generator | Available images |
|---|---:|
| GPT Image 1.5 | 900 |
| Qwen-Image-2512 | 900 |
| Stable Diffusion 3.5 Large | 900 |
| FLUX.2 Dev | 900 |
| Gemini 3 Pro Image | 900 |
| Total | 4,500 |

The images are based on two source-prompt benchmarks:

| Benchmark | Prompts | Generated images |
|---|---:|---:|
| COCO-T2I | 100 | 500 |
| GenAI-Bench | 800 | 4,000 |
| Total | 900 | 4,500 |

Each prompt has one generated image from each of the five generators.

### Generator separation

I selected three generators for training and in-distribution validation.

| Generator | Experimental usage |
|---|---|
| GPT Image 1.5 | Training and ID validation |
| Qwen-Image-2512 | Training and ID validation |
| Stable Diffusion 3.5 Large | Training and ID validation |
| FLUX.2 Dev | Out-of-distribution validation |
| Gemini 3 Pro Image | Additional test evaluation |

FLUX and Gemini were excluded from classifier training.

### Prompt-level separation

Since the same prompts were used across multiple generators, separating images only by generator was not sufficient to prevent content overlap.

I grouped the images using their benchmark and prompt identifiers before assigning them to experimental partitions.

| Partition | Prompt groups | Generators per prompt | AI images |
|---|---:|---:|---:|
| Training | 500 | 3 | 1,500 |
| ID validation | 100 | 3 | 300 |
| OOD validation | 150 | 1 | 150 |
| Final test | 150 | 1 | 150 |
| Total | 900 | - | 2,100 |

The prompt allocation was deterministic and stratified by the source benchmark.

No recorded prompt group was shared across the experimental partitions.

This reduced the possibility of evaluating generated images based on prompts already represented in training.

### Final modern dataset distribution

| Split | GenImage real | DIV2K real | TerraVis AI | Total |
|---|---:|---:|---:|---:|
| Training | 1,000 | 500 | 1,500 | 3,000 |
| ID validation | 300 | 0 | 300 | 600 |
| FLUX OOD validation | 0 | 150 | 150 | 300 |
| Gemini test | 0 | 150 | 150 | 300 |
| Total | 1,300 | 800 | 2,100 | 4,200 |

The real-image partitions were also checked for exact duplicates and overlap.

The resulting dataset contained 2,100 real images and 2,100 AI-generated images.

This dataset was used for Improved C3.

## 9. Final Dataset - Experiment D

Improved C3 increased detection performance on modern generators but performed poorly on several older generators.

Rather than replacing one training distribution with another, I combined the Original C3 and modern training datasets.

### Cross-dataset overlap audit

Before combining the datasets, I performed an exact-image fingerprint audit across the 11,000 original C3 images and 4,200 modern dataset images.

| Comparison | Exact overlaps |
|---|---:|
| Original training and modern training | 1,100 |
| Original training and modern ID validation | 200 |
| Original validation and modern training | 0 |
| Original validation and modern ID validation | 0 |

Some real images from Original C3 had been reused during modern dataset preparation.

I removed the 1,100 duplicate training records and the 200 original training records that overlapped with modern validation.

This allowed me to preserve the modern training dataset and both validation distributions.

### Final training distribution

| Source | Real | AI-generated | Total |
|---|---:|---:|---:|
| Original dataset contribution | 3,700 | 5,000 | 8,700 |
| Modern dataset contribution | 1,500 | 1,500 | 3,000 |
| Total | 5,200 | 6,500 | 11,700 |

### Validation datasets

| Dataset | Real | AI-generated | Total |
|---|---:|---:|---:|
| Original validation | 500 | 500 | 1,000 |
| Modern validation | 300 | 300 | 600 |
| Total | 800 | 800 | 1,600 |

The two validation datasets were kept separate so that model selection could consider performance on both distributions.

The final overlap checks found no exact-byte duplication between the combined training dataset and either validation dataset.

### Sample weighting

The final training set was not balanced by class or dataset origin.

Instead of discarding additional images, I divided the training data into four groups:

- Original real images.
- Original AI-generated images.
- Modern real images.
- Modern AI-generated images.

I calculated sample weights using:

```text
sample_weight = total_training_samples / (4 * group_size)
```

| Training group | Images | Sample weight |
|---|---:|---:|
| Original real | 3,700 | 0.7905 |
| Original AI-generated | 5,000 | 0.5850 |
| Modern real | 1,500 | 1.9500 |
| Modern AI-generated | 1,500 | 1.9500 |

Each group contributed approximately 25% of the total sample weight.

This allowed me to retain the available non-overlapping training images while preventing the larger groups from dominating the weighted training loss.

The resulting 11,700-image dataset was used to train the final Experiment D classifier.

## 10. Evaluation Datasets

The classifiers were evaluated on several image distributions.

| Dataset | Evaluation records | Purpose |
|---|---:|---|
| SD1.4 held-out | 1,000 | Same-generator evaluation |
| ADM held-out | 1,000 | Cross-generator evaluation |
| Midjourney held-out | 1,000 | Cross-generator evaluation |
| GenImage 8K | 8,000 | Broader eight-generator evaluation |
| AI Detector Arena v0.1 | 2,038 | Broader image-distribution evaluation |
| FLUX OOD | 300 | Modern unseen-generator evaluation |
| Gemini | 300 | Additional modern-generator evaluation |
| Real-world pilot | 30 | Small practical evaluation |

The GenImage 8K benchmark covered eight generator groups, with 500 real and 500 generated image records per group.

The separate real-world pilot contained:

| Image source | Images |
|---|---:|
| Real photographs | 15 |
| GPT-generated images | 5 |
| Gemini-generated images | 5 |
| Microsoft-generated images | 5 |
| Total | 30 |

The historical benchmarks were examined during successive development stages. Their later results are treated as retrospective comparisons rather than untouched final test results.

The 30-image pilot provided an additional practical comparison.

Detailed model evaluation results are available in [training.md](training.md).

## 11. Class Labels and Preprocessing

The project uses the following binary label mapping:

| Label | Class |
|---|---|
| 0 | Real |
| 1 | AI-generated |

During the initial experiments, I observed differences in image format and resolution between the real and generated images.

Further experiments showed that JPEG recompression could significantly change the classifier's predictions.

For the final model, I standardized image preprocessing using:

1. RGB image conversion.
2. JPEG encoding with quality 90.
3. 4:4:4 chroma subsampling.
4. The saved CLIP image converter.
5. Extraction of a 512-dimensional CLIP embedding.

The same preprocessing pipeline is used during final model development and application inference.

This helps maintain consistency when processing images from different sources.

## 12. Dataset Quality and Reproducibility

I maintained dataset integrity through:

- Fixed random seeds and deterministic sampling where applicable.
- Balanced sampling during the initial experiments.
- Source and split manifests.
- Hash-based duplicate detection.
- Protection of previously collected evaluation images.
- Prompt-level and generator-level separation for TerraVis.
- Cross-dataset overlap checks before Experiment D training.

These checks helped reduce avoidable data leakage and made the experimental datasets easier to reproduce.

Hash-based checks detect identical encoded images but cannot identify every cropped, resized or recompressed duplicate. Streaming sampling may also be influenced by the ordering of the source dataset.

The saved manifests provide the record of the images selected for each experiment.

## 13. Storage and Research Artifacts

I kept the image datasets separate from the application repository because of their size and usage restrictions.

Prepared datasets, intermediate embeddings and model-development artifacts were preserved privately on Kaggle.

| Kaggle artifact | Purpose |
|---|---|
| GenImage SD1.4 - Balanced 5K Subset | Initial single-generator experiments |
| GenImage Evaluation and Multi-Generator Dataset | Experiment B and held-out evaluation |
| GenImage C3 Multi-Generator 11K | Original C3 dataset |
| AI Image Detector Trained Models-v1 | Initial trained classifiers |
| Final C3 Evaluation Artifacts | Broader evaluation results |
| C3 Modern Multi-Generator Dataset 4.2K | Modern dataset |
| C3 CLIP Embeddings 3.6K V1 | Cached training and ID-validation embeddings |
| C3 Improved CLIP MLP Model V1 | Improved C3 classifier |
| real_world_test_30 | Separate practical evaluation |

The 3.6K embedding collection corresponds to the 3,000 training images and 600 ID-validation images from the modern dataset.

The final Experiment D inference bundle was exported separately for application integration.

## 14. Licensing and Attribution

Drishti is a non-commercial educational project.

The original datasets and prepared image collections are not distributed through this repository.

Each dataset remains subject to its original usage conditions.

| Dataset | Usage conditions |
|---|---|
| GenImage | CC BY-NC-SA 4.0 with additional conditions specified by the maintainers |
| DIV2K | Academic research use only; image copyrights remain with the original owners |
| TerraVis | Component-specific licensing and original image-generation model terms |
| AI Detector Arena | Component-specific terms covering code, metadata and source images |

Official usage conditions:

- [GenImage](https://genimage-dataset.github.io/)
- [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/)
- [TerraVis](https://huggingface.co/datasets/ShyFoo/TerraVis-Annotations)
- [AI Detector Arena](https://github.com/AI-Detect-Arena/benchmark-dataset/blob/main/LICENSE)

The privately prepared datasets combine material from multiple sources. They are not released under a new uniform dataset license.

Clarification regarding public model-weight redistribution and hosted inference has been sought and remains pending.

Credit for the original datasets belongs to their respective researchers, maintainers and image rights holders.

## 15. References

1. Zhu, M., Chen, H., Yan, Q., Huang, X., Lin, G., Li, W., Tu, Z., Hu, H., Hu, J., and Wang, Y. (2023).
   GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image.
   Advances in Neural Information Processing Systems.

   https://arxiv.org/abs/2306.08571

2. Fu, S., Gu, J., Zhou, J., Duan, Z., Zhou, G., and Wu, Q. (2026).
   TerraVis: Towards Evaluation of World-Grounded Visual Consistency in Text-to-Image Generation via MLLM Workflows.

   https://arxiv.org/abs/2610.02959

3. Agustsson, E., and Timofte, R. (2017).
   NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study.
   CVPR Workshops.

   https://data.vision.ee.ethz.ch/cvl/DIV2K/

4. Timofte, R., Agustsson, E., Van Gool, L., et al. (2017).
   NTIRE 2017 Challenge on Single Image Super-Resolution: Methods and Results.
   CVPR Workshops.

5. AI Detector Arena (2026).
   AI Detector Arena Benchmark Dataset, Version 0.1.

   https://doi.org/10.5281/zenodo.18620634

6. nebula. GenImage-arrow.
   Community-hosted Hugging Face conversion of GenImage.

   https://huggingface.co/datasets/nebula/GenImage-arrow
