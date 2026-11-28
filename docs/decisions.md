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

