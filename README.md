# Deepfake video detection

[Interactive case study](https://daksh1511.github.io/video-authenticity-benchmark/) · [Request details by email](mailto:dakshmprajapati@utexas.edu?subject=Request%20for%20details%20%E2%80%93%20Deepfake%20video%20detection)

## Does frame order help detect a fake?

I rebuilt the video classifier from an earlier app project. On a separate set of source videos, the temporal model performed near chance. The result rules out using this version for verification.

**304** clips from 152 matched source pairs.

The original prototype paired an Android app with a Python inference service. This separate experiment uses a frozen ResNeXt-50 encoder and a smaller LSTM. Each video contributes eight frames. A missing face detection triggers a center crop.

I selected one real clip and one related manipulation per source. Three DFDC training partitions supplied 160 training, 48 validation and 96 test clips. I selected checkpoints by validation loss for three seeds and averaged their predictions. All scoring is at video level.

## Interpretation

The 95% paired bootstrap interval for temporal ROC-AUC was 0.404–0.533. At a 0.5 threshold the classifier flagged 40 of 48 real test clips. This sample cannot establish performance on new people or new manipulation methods. No identity-disjoint guarantee is available.

## Reproduction

Run from the project directory in a fresh Python 3.13 environment. Install dependencies with `python -m pip install -r requirements.txt`. Keep existing outputs in a separate copy before rerunning.

This is a fresh research benchmark. It contains neither the private app nor its weights. Only use video you have permission to analyze. The sample is from three training partitions of [DFDC](https://www.kaggle.com/competitions/deepfake-detection-challenge/data), not the challenge leaderboard test. The loader uses a pinned [public mirror](https://huggingface.co/datasets/gonnerthetooner/DFDC-extracted-full). Check dataset terms before downloading.

    python sample.py private/video --download
    python encode.py private/video
    python evaluate.py private/video
    python evaluate.py private/video/temporal.pt path/to/a/permitted.mp4

Alternatively put each permitted partition's metadata.json and clips under private/video/0, 1 and 2, and omit --download. The download uses curl and about 2 GB. The encoder fetches torchvision weights. The script selects one fake per source before sampling frames at 10–90% of the clip. It verifies unique filenames and file hashes. Haar detection falls back to a center crop. Logistic regression uses one frame or the mean of eight. The LSTM ensemble uses validation loss for checkpoint selection. The 2,000-draw bootstrap resamples matched pairs. The confusion matrix uses real then fake for both axes, actual labels by row. Frame reversal is a stress test.

Of 768 test frames, 595 had a detected face. Accuracy was 51.9% across 52 clips with all faces detected and 50.0% across 44 with some fallback. The ensemble was slower than averaging cached features and did not improve ranking. Do not use model scores as evidence for or against a person. No training data, face crops or app credentials are included.
