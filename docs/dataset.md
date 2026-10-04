# Dataset Documentation

## 1. Dataset Overview

**Dataset:** GenImage  
**Official source:** https://github.com/GenImage-Dataset/GenImage  
**Community-hosted conversion:** https://huggingface.co/datasets/nebula/GenImage-arrow  
**Training generator:** Stable Diffusion 1.4  
**Preparation environment:** Kaggle  
**Private prepared dataset:** https://www.kaggle.com/datasets/hoshangwarfade/genimage-sd14-balanced-5k-subset

GenImage is a dataset designed to support AI-generated image detection research. It contains real images and synthetic images produced by several generative models.

We selected the Stable Diffusion 1.4 configuration to establish an initial real-versus-generated image classification baseline. Other generator configurations will be considered for generalization testing.

The prepared image dataset is stored separately from this GitHub repository.

### Licensing and attribution

The prepared subset is derived from GenImage and was accessed through a community-hosted Hugging Face conversion.

The original GenImage repository is the authoritative reference for its usage conditions. The derived subset is currently private and must not be assumed to have unrestricted redistribution rights.

Its source and applicable licensing restrictions must be retained when the dataset is used or shared.

## 2. Why GenImage?

Our objective is not simply to measure performance on randomly divided real and generated images.

We also want to investigate whether a detector trained using examples from one generator can recognize images produced by a different generator.

GenImage was selected because its generator-specific configurations support these two evaluation scenarios:

1. **Same-generator evaluation:** Testing on previously unseen images from the generator used during training.
2. **Cross-generator evaluation:** Testing on generated images from a generator not used during training.

Cross-generator evaluation matters because a classifier may learn artifacts specific to its training generator or dataset rather than generalizable differences.

GenImage does not eliminate dataset bias or guarantee real-world generalization.

## 3. Dataset Access

The official GenImage distribution contains large multipart archives. Downloading the complete dataset was impractical within our initial time and storage constraints.

We therefore used the community-hosted Arrow conversion:

`nebula/GenImage-arrow`

The training configuration was accessed using Hugging Face streaming:

```python
from datasets import load_dataset

train_stream = load_dataset(
    "nebula/GenImage-arrow",
    "sd14-train",
    split="train",
    streaming=True
)
```

The inspected training manifest reported:

| Property | Value |
|---|---:|
| Total records | 323,997 |
| Real images | 162,000 |
| Generated images | 161,997 |
| Arrow shards | 189 |

Streaming allowed us to retrieve records progressively rather than downloading the entire source training configuration.

The source records provided image bytes and associated metadata, including paths, labels, dimensions, generator identifiers and MD5 hashes.

## 4. Prepared Dataset

We collected 5,000 images from the published Stable Diffusion 1.4 training configuration.

The completed subset has the following distribution:

| Split | Real | Generated | Total |
|---|---:|---:|---:|
| Training | 2,000 | 2,000 | 4,000 |
| Validation | 500 | 500 | 1,000 |
| **Total** | **2,500** | **2,500** | **5,000** |

Both subsets were created from the source training configuration.

The published test configuration was not used to construct these training and validation subsets.

### Class labels

The community-hosted conversion uses:

- `0`: Real image
- `1`: AI-generated image

The inspected Stable Diffusion 1.4 configuration uses generator ID `4`.

## 5. Sampling Method

### Initial experiments

Before collecting the final subset, we performed two small pilots:

- A balanced, metadata-only sample of 100 records to verify streaming and sampling logic.
- A 20-image storage pilot to verify image saving and CSV manifest creation.

We also tested shuffled streaming before scaling up collection.

The pilots were development checks, not additional training or validation subsets.

### Final collection procedure

The source training stream was shuffled using:

```python
SEED = 42
BUFFER_SIZE = 256

shuffled_stream = train_stream.shuffle(
    seed=SEED,
    buffer_size=BUFFER_SIZE
)
```

The shuffle operation used a fixed seed and a buffer of 256 records.

Eligible images were assigned to training or validation using a seeded random-number generator with initial selection weights of 80% and 20%.

Class-specific capacity checks prevented further assignment to a split once its target for that class was reached. This produced the exact balanced distribution shown above.

### Duplicate handling

The collection process independently calculated an MD5 hash from each selected image's original encoded bytes.

The calculated hash was compared against the hash supplied by the source dataset.

A shared set of accepted hashes prevented the same MD5 hash from being accepted more than once across training and validation.

Image bytes were saved directly without intentional resizing or recompression.

### Reproducibility limitations

The fixed seed supports reproducibility when the dataset contents, source ordering, library behavior and collection procedure remain consistent.

However, buffer-based streaming shuffle does not guarantee a perfectly uniform random sample across the full source dataset.

The saved manifests provide the definitive record of which images were actually selected.

## 6. Directory Structure and Manifests

The prepared dataset uses the following structure:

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

Each manifest contains these columns:

| Column | Description |
|---|---|
| `original_path` | Original source dataset path |
| `local_path` | Relative path within the prepared dataset |
| `split` | Training or validation |
| `label` | Binary class label |
| `generator` | Source generator identifier |
| `md5` | MD5 hash calculated from the encoded image bytes |
| `width` | Original image width |
| `height` | Original image height |

Relative paths allow the dataset to be mounted in different environments without storing machine-specific absolute paths.

## 7. Data Integrity Verification

The completed dataset was checked before being preserved.

| Check | Verified result |
|---|---|
| Training image count | 4,000 |
| Validation image count | 1,000 |
| Total image count | 5,000 |
| Training class distribution | 2,000 per class |
| Validation class distribution | 500 per class |
| Missing metadata | 0 |
| Missing referenced image files | 0 |
| Repeated MD5 hashes | 0 |

The dataset was subsequently packaged in a ZIP archive containing all 5,000 images and both manifests.

ZIP integrity verification passed.

The private Kaggle Dataset page also displayed the expected total of 5,002 files: 2,500 PNG images, 2,500 JPEG images and two CSV manifests.

These checks establish basic collection integrity. They do not prove that every image is decodable, that all labels are correct or that visually similar images are absent.

## 8. Storage and Access

The prepared subset is stored as a private Kaggle Dataset:

https://www.kaggle.com/datasets/hoshangwarfade/genimage-sd14-balanced-5k-subset

Its displayed size is approximately 1.3 GiB.

Training notebooks can attach this dataset directly through Kaggle's input interface.

Because Kaggle may mount datasets under different directory structures, the actual manifest location should be inspected before constructing image paths.

The prepared image files are not stored in GitHub.

Access to the private Kaggle Dataset requires appropriate account permissions.

## 9. Planned Evaluation Data

The training and validation subsets are complete. Evaluation data will be collected separately.

| Evaluation | Proposed source | Planned distribution | Status |
|---|---|---|---|
| Same-generator | Published SD1.4 test configuration | 500 real, 500 generated | Pending |
| Cross-generator | Published ADM test configuration | 500 real, 500 generated | Pending |

These counts are targets and may change if data access or leakage checks reveal problems.

The same-generator test will measure performance on held-out Stable Diffusion 1.4 examples.

The cross-generator experiment will investigate performance on images generated by ADM, which is not used as the training generator.

Before evaluation, we must check for exact hash overlap with the collected training and validation subsets. We must also investigate possible reuse of real images or visually similar content across generator-specific configurations.

The validation set will be used for model-development decisions. Final test sets must not be repeatedly used for threshold selection or model tuning.

## 10. Known Dataset Limitations

1. **Limited size:** The prepared subset contains 5,000 images rather than the complete source training dataset.

2. **Single training generator:** Training on Stable Diffusion 1.4 does not establish performance on other image generators.

3. **Sampling limitations:** Streaming shuffle improves mixing but does not guarantee a uniformly random sample from the full source dataset.

4. **Near-duplicates:** MD5 identifies identical encoded bytes. Resized, recompressed, cropped or otherwise modified copies can have different hashes.

5. **Potential shortcuts:** Differences in image content, compression, dimensions or source processing could influence model predictions.

6. **Source conversion:** The prepared subset comes from a community-hosted conversion. Provenance and usage conditions should be checked against the original GenImage project.

7. **Possible evaluation overlap:** Reused real images or closely related content across generator configurations could affect later evaluation if not investigated.

Results obtained from this dataset must not be presented as proof that the detector can determine the origin of arbitrary images.

## 11. Dataset Status

**Completed:** Source inspection, streaming access, balanced collection, train/validation manifest creation, basic integrity checks and private dataset preservation.

**Pending dataset-related work:** Complete image-decoding checks, acquire the held-out evaluation subsets, investigate cross-split and cross-generator overlap, and perform the planned robustness evaluation.