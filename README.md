# Predicting Common Voice gender labels from speech

[View the notebook and saved plots](./audio_gender_classification.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/mambabhi/Voice-gender-classification/blob/main/audio_gender_classification.ipynb) · [Reproduce the experiment](#reproduce-the-experiment)

Two callers can say exactly the same words and sound very different. While exploring voice-based customer support at Creospan, I wanted to know how much information about a speaker a model could pick up from the audio alone.

I used PyTorch and TorchAudio to extract **six acoustic features from 9,367 English recordings**. I then trained four scikit-learn classifiers to predict which of two gender labels the speaker had provided to Mozilla Common Voice.

The random forest matched the recorded label on **83.17%** of test clips, compared with **60.85%** for always predicting the more common label. This measures how closely the audio features track the dataset labels. It cannot establish a person’s gender identity or tell us whether a support system treats callers differently.

## Results

All four models used the same 2,810 test clips. The random forest got 2,337 right, **627 more** than the baseline of always predicting `female_feminine` (1,710 correct).

| Classifier | Accuracy | 95% CI for accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Random forest** (100 trees) | **83.17%** | 81.78–84.55% | 0.83 | 0.81 | 0.82 |
| Support vector machine (RBF kernel) | 81.89% | 80.46–83.31% | 0.81 | 0.80 | 0.81 |
| k-nearest neighbors (k = 5) | 81.21% | 79.77–82.65% | 0.80 | 0.80 | 0.80 |
| Logistic regression | 65.48% | 63.72–67.24% | 0.63 | 0.61 | 0.61 |

Macro averages give each label equal weight. The notebook estimates confidence intervals with a normal approximation that treats clips as independent. Multiple clips from one speaker can make these intervals too narrow.

### Where the random forest made mistakes

Each row groups clips by their recorded label. Recall is the share of that row the model classified correctly.

| Recorded label | Predicted `male_masculine` | Predicted `female_feminine` | Recall |
| --- | ---: | ---: | ---: |
| `male_masculine` | **804** | 296 | 73.09% |
| `female_feminine` | 177 | **1,533** | 89.65% |

Recall differed by **16.56 percentage points** between the two labels. The forest had the highest overall accuracy, but k-nearest neighbors correctly classified 18 more `male_masculine` clips and 73 fewer `female_feminine` clips than the forest.

## From a recording to six numbers

### Data and preprocessing

I used the English **[Mozilla Common Voice](https://commonvoice.mozilla.org/en/datasets) 22.0 delta release** dated June 20, 2025. The notebook reads `other.tsv` and matches each row to an MP3 by its `path`. Filtering the `gender` field left 5,701 clips labeled `female_feminine` (encoded as 1) and 3,666 labeled `male_masculine` (0). The analysis excludes other labels and missing entries. One speaker can contribute multiple clips.

TorchAudio loads each file, averages the channels to mono and resamples the waveform to 16 kHz. That gives a three-second clip 48,000 samples. Reducing each clip to six numbers gives the models a fixed input size, at the cost of losing how the sound changes over time. The classifiers never receive the transcript, filename or speaker ID.

### Acoustic features

For the first three features, I used a short-time Fourier transform (STFT) to measure the frequencies present in overlapping windows. Each Hann window spans 1,024 samples (64 ms) and advances by 512 samples (32 ms). The code averages the magnitude at each frequency across all windows before computing the three summaries.

| Feature | What it measures |
| --- | --- |
| Spectral centroid (Hz) | The average frequency, weighted by magnitude. More high-frequency content pulls it upward. |
| Spectral bandwidth (Hz) | How widely the frequencies spread around the centroid, weighted by magnitude. |
| Spectral rolloff (Hz) | The lowest frequency at which the cumulative magnitude reaches 90% of the total. |
| Zero-crossing rate | The fraction of adjacent waveform samples with opposite signs. A hiss can produce many crossings. |
| Estimated pitch (Hz) | The mean of positive fundamental frequency (F0) estimates from TorchAudio, or zero if none remain. |
| Harmonics-to-noise ratio (HNR, dB) | A rough measure of how strongly the waveform repeats, derived from its highest normalized autocorrelation at a nonzero lag. |

### Training and evaluation

Two clips had missing spectral measurements, leaving **9,365 complete rows**. I used a stratified 70/30 split (`random_state=42`) to keep the label proportions similar across the 6,555 training clips and 2,810 test clips.

I fit `StandardScaler` on the training data and applied it to both sets. This matters for k-nearest neighbors because rolloff can vary by thousands of hertz while the zero-crossing rate lies between 0 and 1. Scaling keeps the choice of units from dominating the distance calculation.

The three nonlinear models all exceeded 81% accuracy, while logistic regression reached 65.48%. One possible explanation is that useful thresholds depend on other features. A tree in the forest can split clips by rolloff first, then apply a different bandwidth threshold on each branch.

### What stood out

I expected pitch to be one of the strongest predictors. In the standardized logistic regression, **rolloff and bandwidth had the largest absolute coefficients**, while estimated pitch had the smallest. Two details complicate that interpretation.

- Rolloff and bandwidth were highly correlated (Pearson **r = 0.97**). They carry overlapping information, so it is hard to isolate their individual contributions. The coefficient plot only describes logistic regression.
- The first five clip-level pitch estimates in the saved output range from about 927 to 1,688 Hz. I would check those estimates against the recordings before drawing conclusions about pitch itself.

## Reproduce the experiment

The [notebook](./audio_gender_classification.ipynb) includes the saved correlation heatmap, accuracy chart, coefficient plot, classification reports and confusion matrices. You can inspect them on GitHub without downloading the audio.

1. **Open a copy in [Colab](https://colab.research.google.com/github/mambabhi/Voice-gender-classification/blob/main/audio_gender_classification.ipynb).** The saved run used Python 3.12, scikit-learn 1.6.1 and a T4 GPU. The extraction code falls back to the CPU when CUDA is unavailable.
2. **Prepare the data.** Run the opening `gdown` and extraction cells. The archive is about 1.12 GB. If you already have `cv-corpus-22.0-delta-2025-06-20-en.tar.gz`, upload it to `/content/`, skip the download and run the extraction cell. Check that `DATA_PATH` points to the `en` folder containing `other.tsv` and `clips/`.
3. **Run the setup and metadata cells.** The notebook relies on Colab's PyTorch and TorchAudio installation. For [TorchAudio 2.9 or later](https://docs.pytorch.org/audio/main/generated/torchaudio.load.html), check that a [compatible TorchCodec build](https://github.com/meta-pytorch/torchcodec#installing-torchcodec) is available for MP3 decoding. The notebook creates a 4,000-row `sample_metadata` table. Leave the extraction loop pointed at `metadata` to process all 9,367 labeled clips.
4. **Extract features and train the models.** Run the cells from `extract_features_torch` through the printed `Model Performance Summary`. Stop before the final two Git cells. The analysis uses the dataset clips and needs no separate test MP3.

### Check the results

Run this in a new cell after training to compare the random forest with the most common label in the training set.

```python
majority_label = y_train.mode().iat[0]
predictions = models["Random Forest"].predict(X_test_scaled)

print(X_train.shape, X_test.shape)
print(f"Baseline accuracy = {(y_test == majority_label).mean():.2%}")
print(f"Forest accuracy = {(y_test == predictions).mean():.2%}")
```

The saved run had shapes `(6555, 6)` and `(2810, 6)`, with 60.85% baseline accuracy and 83.17% forest accuracy. Exact results can vary with audio decoding and library versions.

**Reusing the features.** The notebook writes `pre_processed.csv` before dropping incomplete rows and trains directly from the in-memory table. In the saved run, `hnr_mean` contains PyTorch tensors. To reuse the CSV as a numeric feature table, change the HNR entry in the feature function's return dictionary to `"hnr_mean": float(hnr_mean)` before running extraction.

## What I would test next

- **Generalization to new speakers.** The current split operates on individual clips, so the same speaker may appear in both sets. I would group by `client_id`, compare models on a separate validation set and reserve unseen speakers for the final test.
- **Which features help.** After checking the pitch estimates, I would compare a pitch-only model with the full model, then remove one feature at a time. Removing bandwidth and rolloff together would show how much the model depends on them as a pair.
- **Customer support outcomes.** Common Voice contains read speech. I would have different speakers make the same support requests under matched conditions, then compare answer accuracy, task completion and escalation rates. That would directly test whether callers receive different service.
