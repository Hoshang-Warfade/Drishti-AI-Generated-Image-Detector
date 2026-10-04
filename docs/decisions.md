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

Separate test data will be collected later.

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

Second notebook for data preparation is because Kaggle's dataset-creation interface wasn't showing all the saved output files correctly.

Separating these tasks also prevents me from accidentally rerunning the complete data-collection process while training the model.