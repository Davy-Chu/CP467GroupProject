# CP467GroupProject
Group Project repository for CP467A, taught by prof. Zia Ud Din, Group members: David Hu, Jacob Jung, Roshni Mahindru, Paarth Bagga, Linda Basha
# Traffic Sign Recognition: Classical vs Deep Learning

This project compares a classical computer vision approach with a deep learning approach for traffic sign recognition using the German Traffic Sign Recognition Benchmark (GTSRB).

The goal is to evaluate not only classification accuracy, but also how robust each approach is under degraded image conditions such as reduced brightness, added noise, and motion blur.

## Approaches

### HOG + SVM
The classical pipeline resizes images to 32×32, converts them to grayscale, and extracts 324-dimensional Histogram of Oriented Gradients (HOG) features (9 orientations, 8×8-pixel cells, 2×2-cell blocks, L2-Hys normalization). A StandardScaler and an RBF Support Vector Machine (SVM) classify the features. Validation accuracy selects among C = 0.1, 1, and 10; the saved model uses C = 10 and gamma = "scale".

### Convolutional Neural Network
The deep learning pipeline uses a CNN implemented in PyTorch to automatically learn visual features and classify traffic signs. It takes 32×32 RGB images scaled to [0,1], uses three convolution/ReLU/max-pooling blocks with 32, 64, and 128 filters, then a 256-unit fully connected layer, dropout (0.5), and 43 output scores. Training uses Adam (learning rate 0.001), cross-entropy loss, batch size 64, and 10 epochs, retaining the weights with the best validation accuracy.

Both models are trained on clean images only, using the same stratified 80/20 training/validation split with seed 42 (31,367 training and 7,842 validation images).

## Evaluation

Both models are evaluated using:

- Classification accuracy
- Macro F1-score
- Accuracy drop relative to each model's clean baseline
- Confusion matrices
- Training time
- Average inference time per image

The final-evaluation notebook tests on both the original GTSRB test set and degraded versions containing:

- Reduced brightness (factor 0.5)
- Gaussian noise (standard deviation 0.05 on [0,1])
- Horizontal motion blur (9-pixel kernel)

Additional preprocessing experiments apply histogram equalization to reduced-brightness images and Gaussian filtering (3×3 kernel, sigma 1.0) to noisy images, without retraining. Degradations and preprocessing are generated in memory using the shared utilities.

`03_final_evaluation.ipynb` provides the common official-test comparison and CPU timing method for both saved models. It measures model-only and end-to-end inference at batch size one, excluding file decoding. The committed per-model results are validation experiments; the complete combined final-test outputs have not yet been committed (see Results and Model Storage).

## Dataset

German Traffic Sign Recognition Benchmark (GTSRB)

- 43 traffic sign classes
- 39,209 training images
- 12,630 test images

Dataset source:  
https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign

The raw dataset is not included in the current checkout; `Dataset/raw/` is
ignored by Git. Both model notebooks download the complete dataset using
`kagglehub`. The setup and final-evaluation notebooks can use a complete Google
Drive copy or a local `Dataset/raw/` folder. Do not commit separate brightness,
noise, blur, equalized, or filtered datasets: generate those images in memory
with the shared utilities. `Meta.csv` describes classes; it does **not** label
the training/test images. All runs require the complete labeled dataset and
must pass validation.

The loader supports the Kaggle layout below (case-sensitive on Colab/Linux).
Extract the download first; point at this folder, not its parent or a ZIP file.

```text
raw/
|-- Train.csv                # Path and ClassId columns; 39,209 rows
|-- Test.csv                 # Path and ClassId columns; 12,630 rows
|-- Train/0/ ... Train/42/   # original training images
|-- Test/                    # original test images
|-- Meta.csv                 # optional for model loading
`-- Meta/                    # optional sign icons
```

CSV image paths are relative to `raw/`, such as `Train/0/00000_00000_00000.png`
or `Test/00000.png`; labels must be integer IDs 0 through 42. This setup does not
translate other GTSRB distributions (for example, original PPM archives) automatically.

## Technologies

- Python
- OpenCV
- scikit-image
- scikit-learn
- PyTorch
- torchvision
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Google Colab

## Team

- Jacob Jung
- Linda Basha
- Paarth Bagga
- David Hu
- Roshni Mahindru

## Project Goal

The final comparison examines accuracy, robustness to image degradation, the effect of preprocessing without retraining, and the training and inference costs of the CNN and HOG + SVM pipelines.

## Repository Structure

```text
CP467GroupProject/
|-- Dataset/raw/                 # optional local dataset; ignored, not included
|-- notebooks/
|   |-- 00_data_setup.ipynb      # environment, validation, summary, sample grid
|   |-- 01_hog_svm.ipynb         # HOG extraction, SVM tuning, validation, saving
|   |-- 02_cnn.ipynb             # CNN training, validation/test experiments, saving
|   `-- 03_final_evaluation.ipynb # saved-model test comparison, timing, figures
|-- src/
|   |-- __init__.py
|   |-- config.py               # paths, seeds, image size, shared conditions
|   |-- data_utils.py           # metadata, RGB loading, validation, shared split
|   `-- degradations.py         # degradation and optional preprocessing helpers
|-- results/
|   |-- metrics/                # per-model validation metrics, configs, training logs
|   |-- plots/
|   |-- confusion_matrices/
|   `-- metrics.csv             # earlier CNN-only results; final run replaces this
|-- models/                     # saved hog_svm.pkl and cnn.pt
|-- tests/test_setup.py         # utility checks using temporary test fixtures
|-- .gitignore
`-- requirements.txt
```

Both model pipelines are implemented and trained artifacts are committed.
The final-evaluation notebook loads these artifacts without retraining and
generates the combined test metrics, timing tables, and report figures.

## Getting Started in Google Colab

1. Start with [00_data_setup in Colab](https://colab.research.google.com/github/Davy-Chu/CP467GroupProject/blob/main/notebooks/00_data_setup.ipynb).
2. In the first configuration cell, keep `USE_DRIVE = True` and change
   **`DRIVE_DATA_ROOT`** to the shared dataset folder. This is the **one dataset
   path teammates may need to change in this setup notebook**. The supplied
   `/content/drive/MyDrive/CP467_Traffic_Signs/data/raw` is an example only.
   If the shared folder appears under **Shared with me**, first add a shortcut
   under **My Drive** and use the shortcut's path.
3. Run the mount/setup cells and authorize Google Drive access in Colab. The
   notebook finds an existing code checkout or clones this repository into
   `/content/CP467GroupProject` and makes `src/` importable automatically.
   The code checkout and Drive dataset are separate locations.
4. Run the dependency imports. If a library is missing, set
   `INSTALL_DEPENDENCIES = True` in the dependency cell and rerun it. Restart
   the runtime if installation requests it, set the flag back to `False`, and
   rerun from the top. A working Colab environment needs no reinstall.
5. Run dataset validation, inspect the counts, class distribution and sample
   grid, and compare the printed **split ID** with teammates. Missing files,
   labels, classes, or incomplete counts stop execution with diagnostics.
   The default checks every file path and decodes one image per class per split;
   use `check_images="all"` to decode every image for a complete corruption scan.
6. Choose your model notebook:

   - [01_hog_svm in Colab](https://colab.research.google.com/github/Davy-Chu/CP467GroupProject/blob/main/notebooks/01_hog_svm.ipynb):
     run the setup, KaggleHub download, HOG extraction, SVM tuning, and validation
     cells to train and save the classical model.
   - [02_cnn in Colab](https://colab.research.google.com/github/Davy-Chu/CP467GroupProject/blob/main/notebooks/02_cnn.ipynb):
     optionally choose **Runtime → Change runtime type → GPU**, then run the
     setup, KaggleHub download, training, evaluation, and saving cells.

   Both model notebooks install `kagglehub` in a notebook cell and currently
   assign `DATA_ROOT` from its download, regardless of `DRIVE_DATA_ROOT`.
   To use Drive/local files instead, replace that assignment with
   `DATA_ROOT = get_data_root(USE_DRIVE, DRIVE_DATA_ROOT)` and set `USE_DRIVE`
   appropriately (the HOG notebook explicitly sets it to `False`).
7. For the common final comparison, open
   [03_final_evaluation in Colab](https://colab.research.google.com/github/Davy-Chu/CP467GroupProject/blob/main/notebooks/03_final_evaluation.ipynb).
   In Cell 1, set `DRIVE_DATA_ROOT` or `DATA_ROOT_OVERRIDE` to a complete dataset,
   keep both models selected and full-count checks enabled, then run the cells
   after finalizing the models and experiment settings. Check the printed split
   IDs against the saved configurations. This notebook uses CPU for both models,
   writes the combined results, and offers a ZIP download for committing them.

No external API key, Kaggle key, or Google credentials file is needed for training
when using a complete local/Drive dataset. Drive authorization happens
interactively in Colab; never save tokens or passwords in notebooks.

**Code already on Drive:** after mounting Drive, change to the folder containing
`src/` and `requirements.txt` before running the project-code setup cell:

```python
from google.colab import drive
drive.mount("/content/drive")
%cd /content/drive/MyDrive/CP467GroupProject
```

That example is the **code checkout** path; adjust it only if you intentionally
keep the code on Drive. The default automatic clone needs no code-path change.
To use an existing Colab clone instead, use `%cd /content/CP467GroupProject`.
Cloning happens only when absent: to update an existing clone, save your edits
first, then run `git pull --ff-only` from its root.

### Local fallback

From a cloned project root, create a virtual environment and install dependencies:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell (use instead of source):
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open the notebooks using your notebook editor with this environment selected
(install `ipykernel` if the editor requires it). They find the project root from
the root or `notebooks/` working directory. Local runs default to
`USE_DRIVE = False`; setup and final evaluation then select `Dataset/raw/`,
which you must populate first (or set `DATA_ROOT_OVERRIDE` for final evaluation).
The model notebooks use KaggleHub by default as described above.
No machine-specific absolute path is embedded in the project.

## Shared Experiment Rules

- `src/config.py` defines 43 classes, 32×32 RGB input, seed 42, and a 20%
  validation fraction. `seed_everything()` seeds Python, NumPy, and PyTorch.
- Both notebooks call `make_train_validation_split(training_metadata)`.
  It sorts by relative path and makes the same stratified 80/20 split with seed
  42, independent of CSV row order or the Drive/local absolute root. With the
  complete dataset this yields 31,367 training and 7,842 validation images.
  Record `SPLIT_ID` (a fingerprint of the actual rows/labels) with results;
  compare it across teams before training. Keep library versions consistent
  if split IDs differ. Do not create another split inside either pipeline.
- Keep the official 12,630-image test set untouched until final evaluation.
  Model choices, preprocessing choices, and fitted scalers use training and
  validation only. No test-set tuning, including on degraded test images.
- `load_image` returns resized **RGB uint8**. Use `apply_condition(image,
  condition, image_id=row.Path)` on that common image, then optional shared
  preprocessing, then model-specific grayscale/HOG or tensor normalization.
  This fixes transform order and input size across both pipelines.
- Conditions are `clean`, `brightness` (factor 0.5), `noise` (Gaussian standard
  deviation 0.05 on [0,1]), and `motion_blur` (9-pixel horizontal kernel).
  These are shared starting severities, not tuned model hyperparameters.
  Change `DEGRADATION_PARAMS` together if the experiment plan changes.
  Noise uses seed 42 plus a stable hash of the CSV-relative image path, so
  shuffling or batching does not change the noisy image. Do not use an absolute
  path or batch index as `image_id`.
- All transforms preserve dtype, shape, and valid intensity range; they accept
  uint8 [0,255] or floating [0,1], in grayscale or RGB. Optional
  `equalize_histogram` and `gaussian_filter` are not automatic. Float histogram
  equalization uses 8-bit quantization. Record preprocessing and parameters
  for each experiment so results with/without preprocessing remain distinct.
- GPU determinism can vary across versions/devices. The CNN training DataLoader
  uses a generator seeded with 42 and defaults to no worker subprocesses. Seed
  any random workers if multiprocessing is added.

## Results and Model Storage

`results/metrics/` contains the saved validation metrics and configurations for
both models, plus the SVM hyperparameter search and CNN training history. Both
configurations identify `evaluation_split: "validation"` and split ID
`43b66458595c7cd9`. These metrics must not be presented as official-test results.

The current `results/metrics.csv` contains four earlier CNN-only rows with split
ID `2947e8e993860c74`; it is not the completed comparison of the saved models.
`03_final_evaluation.ipynb` has no saved execution outputs, and its
`final_comparison.csv`, `final_timing.csv`, and `final_evaluation_config.json`
are not yet present. Running it replaces `results/metrics.csv` with one row per
model/condition/preprocessing combination (12 rows with the default settings):

| Column | Definition |
| --- | --- |
| `model` | `hog_svm` or `cnn` |
| `condition` | `clean`, `brightness`, `noise`, or `motion_blur` |
| `preprocessing` | `none` or the optional preprocessing name and parameters |
| `accuracy` | Fraction correct, in [0,1] |
| `macro_f1` | Macro F1 over labels 0–42, `zero_division=0`, in [0,1] |
| `training_time_seconds` | Saved training duration; selected SVM fit or CNN training/validation loop, repeated across test conditions |
| `inference_time_ms` | CPU end-to-end milliseconds per clean image at batch size one; median of repeated means, reused across conditions |
| `seed` | Shared seed, initially 42 |
| `split_id` | Printed shared split fingerprint |

Use explicit labels 0–42 for both macro F1 and confusion matrices. Save plots in
`results/plots/` and matrices/figures in `results/confusion_matrices/`. In the
experiment notebook, record library versions, hardware, model settings,
degradation parameters, batch size, timing boundaries, and whether preprocessing
is included. Agree on timing boundaries and hardware across both teams; warm up
inference and synchronize CUDA before/after GPU timing. The final-evaluation
notebook uses 500 shared clean images, 20 warm-up images, three timing repeats,
and one PyTorch CPU thread by default. Model-only timing starts with HOG features
or tensors already prepared; end-to-end timing includes grayscale/HOG or tensor
conversion from resized RGB. Neither includes file decoding, degradation, or
optional preprocessing. The earlier validation timing includes file loading
and should not be mixed with this final timing table. SVM training time excludes
HOG extraction and the other C candidates; CNN training time includes validation
within the epoch loop, so these are not total pipeline training costs.

The final notebook also writes `results/metrics/final_comparison.csv` (including
accuracy drop), `final_timing.csv`, `final_evaluation_config.json` (split IDs,
settings, hardware, library versions, and model hashes), and `test_predictions.npz`.

The trained artifacts are committed as `models/hog_svm.pkl` (scaler/SVM pipeline)
and `models/cnn.pt` (PyTorch state dictionary). Put temporary
checkpoints under `models/checkpoints/` (ignored), and keep unnecessarily large
artifacts on Drive with their location documented. The `models/`, `notebooks/`,
`src/`, and `results/` directories remain trackable; `Dataset/raw/` is ignored.

## Development Workflow

Work/run experiments in Colab → save notebook → commit updated `.ipynb`, shared
code, and real results to GitHub. In Colab, use **File → Save a copy in GitHub**
or download the notebook and commit it from your local checkout. Prefer a feature
branch and a pull request for review; edits to cloned `src/` files also need to
be saved and committed. The Colab `/content` filesystem is temporary, so save
important code and artifacts before ending a session. Avoid committing noisy
outputs, secrets, or generated dataset copies.

Run the shared utility checks locally from the root after installing requirements:

```bash
python -m unittest discover -s tests -v
```

These use small, temporary synthetic test fixtures only; they never replace or
write to `Dataset/raw/`. Real dataset readiness is checked in `00_data_setup`.

## Team Workstreams

- HOG + SVM
- CNN
- Shared preprocessing and degradation
- Evaluation and results
- Report and documentation

Coordinate shared split, transformation, and metric changes before running
experiments. Individual responsibilities remain as agreed by the group.
