# Archived C3 local inference experiment

This small VS Code proof of concept tested binary and selective classification
on 17 images and provided local inference evidence for the C3 research notebook.
The results motivated further modern-generator generalization research.
It is not part of the final production application.

The original scripts, model and policy, saved verification data, and personal test
images are kept here. Model binaries and personal images remain local and are
ignored by Git. `test_image.jpg` is the separate single-image smoke-test input.

Historical commands using `backend/app/<script>.py` now use
`experiments/c3_local_inference/<script>.py` from the repository root. Internal
paths point to this archive; inference behavior and thresholds are unchanged.
Running the scripts requires the original environment and cached CLIP weights.
