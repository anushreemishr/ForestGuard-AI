# 🌲 ForestGuard AI

**Intelligent Forest Fire Detection and Environmental Risk Prediction System Using Deep Learning and Machine Learning**

*B.Tech CSE-AI final-year major project.* Every number in this README was produced by the code in this repository (`outputs/`, `models/model_config.json`) and inserted automatically by `scripts/render_docs.py`.

---

## 1. Introduction
ForestGuard AI is a Streamlit application with three AI modules:

| Module | Task | Technique | Result (independent test set) |
|---|---|---|---|
| A. Fire detection | Classify a forest image as **Fire / No Fire** | Transfer learning, best of 3 CNNs (**MobileNetV3Large**) | **98.60% accuracy**, 98.22% fire recall (1575 images) |
| B. Environmental risk | Estimate how fire-conducive the weather is | Gradient Boosting (4 weather inputs) / Random Forest (+ FWI indices) on UCI Algerian Forest Fires | 85.25% / 98.36% accuracy |
| C. Explainable AI | Show which pixels drove the decision | Grad-CAM on layer `activation_19` | Visual heatmap |

Image detection and environmental risk are **separate tasks**: detecting fire in an image does not predict future fires, and neither module predicts fire location, time or spread.

## 2. Problem statement
Forest fires spread fast and are often detected late by patrols, watch-towers or coarse satellite products. We need (a) an automatic way to recognise visible fire in camera/drone images and (b) a quick indicator of whether weather conditions favour fire, both evaluated honestly on data the models have never seen.

## 3. Objectives
1. Build and compare pretrained CNNs for Fire / No Fire image classification.
2. Prevent data leakage (near-duplicate drone frames) and evaluate on an independent test set.
3. Target ≥ 90 % test accuracy, reported honestly.
4. Train an ML model for environmental fire-risk assessment from real labelled data.
5. Explain image predictions with Grad-CAM.
6. Deliver a tested Streamlit dashboard.

## 4. Features
- Image upload (JPG/PNG/BMP/WEBP) or one-click held-out test samples, Fire / No Fire result, confidence, P(Fire), model name
- Grad-CAM heatmap next to the input image
- Risk assessment with basic weather or weather + Fire Weather Index components; Low / Moderate / High category, probability, contributing factors, input validation and extrapolation warnings
- Model-performance page: comparison table, test metrics, confusion matrix, classification report, training curves, risk-model results and dataset EDA
- About page with methodology, architecture diagrams, limitations and future scope

## 5. Dataset sources
| Dataset | Original source | Download | Licence |
|---|---|---|---|
| UAVs-FFDB: UAVs-based Forest Fire Detection Database (Mowla, Asadi, Tekeoglu, Masum, Rabie; *Data in Brief* 55, 2024, 110706) | Mendeley Data, doi:10.17632/5m98kvdkyt | https://data.mendeley.com/datasets/5m98kvdkyt/3 (folder "Original Image Dataset (Raw Images)") | CC BY 4.0 |
| Dataset for Forest Fire Detection ("DeepFire", Khan et al.) | Mendeley Data, doi:10.17632/gjmr63rz2r.1 | https://data.mendeley.com/datasets/gjmr63rz2r/1 | CC BY 4.0 |
| Algerian Forest Fires (F. Abid, 2019) | UCI ML Repository id 547, doi:10.24432/C5KW4N | https://archive.ics.uci.edu/dataset/547/algerian+forest+fires+dataset | CC BY 4.0 |
| DS and DSX: Multi-Scenario Fire Classification Datasets with a Hard-Negative Confusor Challenge Set (Zhong, Liang, He, Yi, 2026) | Zenodo, doi:10.5281/zenodo.24358401 | https://zenodo.org/records/24358401 | CC BY 4.0 |
| Wikimedia Commons photos: categories "Sunlight through trees", "Crepuscular rays (in forests)", "Wildfires", "Forest fires" and related | Wikimedia Commons | https://commons.wikimedia.org (per-file links in `docs/commons_attribution.md`) | per file: CC0 / public domain / CC BY / CC BY-SA |

`python scripts/download_data.py` downloads the first three and verifies SHA-256 checksums. DS and DSX: `powershell -File data/downloads/get_ds.ps1` (DS, MD5-checked) and `DSX.zip` from the same Zenodo record, extracted to `data/raw/dsx/`. The Commons photos are downloaded by `python scripts/add_commons_sunlight.py`; author, license and source page of every photo are listed in [docs/commons_attribution.md](docs/commons_attribution.md).

## 6. Dataset description
**Images (11,014 total, 5,493 Fire / 5,521 No Fire):**
- *UAVs-FFDB*: 1,643 raw RGB PNG frames (353×314 to 640×480) captured by an S500 quadcopter with a Raspberry Pi camera at 5-15 m altitude, Adana, Turkey. Four classes mapped to binary: Pre-Evening Fire Incident (791) + Evening Fire Incident (354) → **Fire**; Pre-evening Forest condition (212; the paper reports 222) + Evening Forest condition (286) → **No Fire**. The authors' augmented images were **not** used (to avoid leakage).
- *DeepFire*: 1,900 RGB JPG images (250×250) of forest landscapes collected from web search engines, 950 fire / 950 no fire.
- *DS subset (hard negatives)*: 4,827 images added by `scripts/add_ds_hard_negatives.py`: every DS no-fire image whose name marks a fire-like scene (1,930 sunsets, sunrises, fire-coloured clouds, red cars, lights) plus 600 ordinary forest/landscape no-fire images, and the same number of DS fire images so that "DS-looking photo" is not a shortcut. 207 picked images were near-duplicates of DSX challenge images and were removed. The DS subset is split 70/15/15 by near-duplicate group; the UAVs-FFDB and DeepFire split is unchanged.
- *DS hard-negative mining*: 1,483 more DS images added by `scripts/mine_ds_hard_negatives.py`. All 12,668 DS no-fire images not used yet were scored by the trained model; it called 475 of them "Fire". Those with P(fire) ≥ 0.2 were added (plus the same number of DS fire images), with the same DSX/duplicate checks.
- *Wikimedia Commons* (961 no fire / 200 fire): real photos of **sunlight shining through trees** and crepuscular rays, which none of the other datasets contains in any number, plus wildfire photos so that "looks like a Commons photo" is not a shortcut for "no fire". 335 Commons "wildfire" files without visible fire (maps, burnt aftermath, vehicles) were dropped. Near-duplicates of DSX, of existing images and of the user check photo in `assets/user_checks/` were removed.
- *DSX* (500 images, 250 fire / 250 no fire): used **only for testing**, never for training or model selection. It contains small or unobvious fires and fire-like confusors (sunsets, glowing clouds, lamps, red objects, fog).

Quality checks: 0 corrupted files, 14 byte-identical duplicates, 25,855 image pairs with embedding cosine similarity ≥ 0.95 (mostly consecutive drone frames).

**Environmental:** 244 daily records (June-September 2012), Bejaia and Sidi-Bel Abbes regions of Algeria, 138 fire / 106 not fire. Features: Temperature (°C), RH (%), Ws (km/h), Rain (mm), FFMC, DMC, DC, ISI, BUI, FWI. Target `Classes` = whether a fire occurred that day. One malformed row (`14.6 9`) is repaired in code.

## 7. Technologies
Python 3.13 · TensorFlow 2.22 / Keras 3.16 · scikit-learn 1.9 · Pandas · NumPy · OpenCV · Pillow · Matplotlib · Streamlit 1.68 · Joblib · pytest. CNNs trained on an NVIDIA GeForce RTX 2050 (4 GB) through WSL2 Ubuntu (TensorFlow has no GPU support on native Windows); inference times are measured on the CPU, and the app needs no GPU.

## 8. Project structure
```
ForestGuard-AI/
├── app.py                         Streamlit dashboard (5 pages)
├── requirements.txt  README.md  .gitignore  .streamlit/config.toml
├── assets/samples/                8 held-out TEST images for the demo
├── data/
│   ├── raw/                       downloaded datasets (re-create with scripts/download_data.py)
│   ├── processed/                 splits.csv, inventory, 224x224 images
│   └── environmental/             Algerian_forest_fires_dataset_UPDATE.csv
├── models/
│   ├── best_forest_fire_model.keras   selected CNN
│   ├── model_config.json              class map, input size, preprocessing, metrics
│   ├── fire_risk_model.pkl            risk pipelines (both feature sets)
│   ├── preprocessing_pipeline.pkl     fitted imputer + scaler of the default risk model
│   └── candidates/<model>/            every trained CNN + results.json + predictions
├── notebooks/                     01 dataset exploration · 02 model comparison · 03 risk assessment
├── src/
│   ├── config.py                  paths and constants
│   ├── data_preprocessing.py      inventory, duplicates, leakage-safe split, EDA
│   ├── model_training.py          transfer learning for 4 CNNs
│   ├── model_evaluation.py        metrics, comparison, selection, plots
│   ├── fire_detection.py          image loading, preprocessing, prediction
│   ├── gradcam.py                 Grad-CAM
│   └── risk_prediction.py         environmental risk training + inference
├── scripts/                       download_data, make_diagrams, cross_dataset_experiment, build_notebooks, render_docs
├── outputs/                       dataset_analysis/ model_comparison/ evaluation/ gradcam/ environmental/ testing/
├── docs/                          architecture/workflow/data_flow/model_architecture.png, project_report.md,
│                                  ppt_outline.md, viva_questions.md, testing_report.md, about.md
└── tests/                         test_preprocessing / test_prediction / test_risk_assessment / test_app
```
*Changes from the suggested structure:* `src/config.py` (one place for paths), `scripts/` (one-off utilities), `assets/samples/` (demo images), `models/candidates/` (all compared models), `tests/test_app.py` (app tests), `outputs/environmental/` and `outputs/testing/`.

## 9. Model methodology
1. **Leakage-safe split.** Near-duplicate images are grouped (flight-ordered evening frames in 10-second chunks; other images by average-linkage clustering of ImageNet embeddings, cosine distance 0.08; identical files forced together). A stratified *group* split (70/15/15) puts each group in exactly one split: 7,865 train / 1,574 validation / 1,575 test images, 8,570 groups. Splitting happens before any augmentation.
2. **Transfer learning.** ImageNet backbone (`include_top=False`) → GlobalAveragePooling → Dropout 0.3 → Dense(1, sigmoid). Stage 1: backbone frozen, Adam 1e-3, ≤ 8 epochs. Stage 2: top 30-40 backbone layers unfrozen (BatchNorm stays frozen), Adam 1e-5, ≤ 6 epochs. EarlyStopping (patience 2, restore best) and ModelCheckpoint on validation loss; class weights for the remaining class imbalance.
3. **Architecture-specific preprocessing** (`keras.applications.<arch>.preprocess_input`), stored in `model_config.json` and re-applied at inference.
4. **Augmentation (training batches only):** horizontal flip, rotation ±18°, zoom ±10 %, shift ±5 %, brightness ±15 %, and a **synthetic sun glare** (bright core + warm halo with light rays) on 35 % of images of *both* classes with the label unchanged, so a glare alone cannot decide fire / no fire (`add_sun_glare` in `src/model_training.py`; `FG_GLARE=0` turns it off). No colour/hue changes (fire colour matters).
5. **Selection on validation data only:** 3 candidates; among those within 1 pp of the best validation fire-F1, the highest validation fire recall wins (ties → faster). The test set is used once for reporting.

## 10. Model comparison (actual results)
| Model            | Val Acc   | Val F1 (Fire)   | Test Acc   | Test Precision (Fire)   | Test Recall (Fire)   | Test F1 (Fire)   |   Test ROC-AUC |   Missed fires (test) |   False alarms (test) |   Params (M) |   Model size (MB) |   Train time (min) |   Inference (ms/img, CPU) |
|:-----------------|:----------|:----------------|:-----------|:------------------------|:---------------------|:-----------------|---------------:|----------------------:|----------------------:|-------------:|------------------:|-------------------:|--------------------------:|
| MobileNetV3Large | 97.40%    | 97.39%          | 98.60%     | 98.98%                  | 98.22%               | 98.60%           |         0.9979 |                    14 |                     8 |          3   |              29.3 |               19.9 |                     160.2 |
| EfficientNetB0   | 97.08%    | 97.07%          | 97.59%     | 97.59%                  | 97.59%               | 97.59%           |         0.9957 |                    19 |                    19 |          4.1 |              33.4 |               19.3 |                     310.3 |
| DenseNet121      | 95.49%    | 95.51%          | 96.19%     | 97.15%                  | 95.17%               | 96.15%           |         0.9941 |                    38 |                    22 |          7   |              36.2 |               36.7 |                     415.2 |

Val = validation split (used for early stopping and selection). Test = independent split (1575 images), never used for any decision. Inference = batch size 1 on a 4-core CPU.

![test metrics](outputs/model_comparison/test_metrics_comparison.png)

## 11. Evaluation results of the selected model (MobileNetV3Large)
| Metric (independent test set, 1575 images) | Value |
|---|---|
| Accuracy | **98.60%** |
| Precision (Fire) | 98.98% |
| Recall (Fire) | 98.22% |
| F1 (Fire) | 98.60% |
| Macro F1 | 98.60% |
| ROC-AUC | 0.9979 |
| Confusion matrix | TN 780 · FP 8 · FN 14 · TP 773 |

Per source:

| Test subset   |   Images | Accuracy   | Fire recall   | Fire precision   | Confusion matrix [[TN,FP],[FN,TP]]   |
|:--------------|---------:|:-----------|:--------------|:-----------------|:-------------------------------------|
| Commons       |      166 | 98.19%     | 96.55%        | 93.33%           | [[135, 2], [1, 28]]                  |
| DS            |      902 | 97.89%     | 97.16%        | 98.67%           | [[438, 6], [13, 445]]                |
| DeepFire      |      272 | 100.00%    | 100.00%       | 100.00%          | [[136, 0], [0, 136]]                 |
| UAVs-FFDB     |      235 | 100.00%    | 100.00%       | 100.00%          | [[71, 0], [0, 164]]                  |

**90 % target:** met - the selected model reached 98.60% on the independent test set. Test accuracy of all 3 candidates ranged from 96.19% to 98.60%.

**Cross-dataset check (extra robustness experiment, `scripts/cross_dataset_experiment.py`, EfficientNetB0 stage-1 only):**

| Trained on   | Same-dataset test acc   | Tested on (unseen dataset)   | Accuracy   | Fire recall   | No-Fire recall (specificity)   |
|:-------------|:------------------------|:-----------------------------|:-----------|:--------------|:-------------------------------|
| DeepFire     | 98.90%                  | UAVs-FFDB                    | 89.35%     | 93.36%        | 80.12%                         |
| UAVs-FFDB    | 100.00%                 | DeepFire                     | 72.32%     | 45.79%        | 98.84%                         |

Result: trained on DeepFire: 98.90% on its own test images vs 89.35% on UAVs-FFDB; trained on UAVs-FFDB: 100.00% on its own test images vs 72.32% on DeepFire. Accuracy drops clearly on a dataset the model has never seen, so the main test score is valid for images similar to these two datasets, not a guarantee for every real forest camera.

**Fire look-alikes: hard-negative challenge test (DSX, `scripts/dsx_challenge_eval.py`).** Models trained only on UAVs-FFDB + DeepFire called about half of all sunsets, sunrises, glowing clouds and lamps "Fire". Baseline models vs the final models (after DS hard negatives, hard-negative mining, sun-glare augmentation and the Commons sunlight photos), on the same 500 unseen DSX images:

| Model            | DSX accuracy before   | DSX accuracy after   |   False alarms before (of 250) |   False alarms after (of 250) |   Missed fires before (of 250) |   Missed fires after (of 250) |
|:-----------------|:----------------------|:---------------------|-------------------------------:|------------------------------:|-------------------------------:|------------------------------:|
| MobileNetV3Large | 61.80%                | 91.20%               |                            122 |                            12 |                             69 |                            32 |
| EfficientNetB0   | 66.20%                | 92.80%               |                            122 |                             9 |                             47 |                            27 |
| DenseNet121      | 59.00%                | 87.40%               |                            122 |                            18 |                             83 |                            45 |

ResNet50 is not in the final comparison: fine-tuning it on the larger dataset ran out of the 4 GB GPU memory three times (batch 32 and 16 with XLA, batch 32 without XLA), so the final model was selected among the other three. On the earlier, smaller dataset it scored like the others; on DSX it had the same false-alarm problem (116 of 250).

DSX is much harder than the main test set (small, distant fires and deliberate look-alikes), so its accuracy is the better guide to behaviour on unusual real-world images.

**Sunlit-forest false alarm: step-by-step fix (`scripts/sunlight_fix_history.py`).** A user photo of sunbeams shining through a forest (no fire) was classified as Fire; Grad-CAM showed the model looking at the bright sun. The photo (`assets/user_checks/sunlight_forest_nofire.png`) was never used for training. P(fire) of MobileNetV3Large for this photo and its DSX result after each step:

| Step                                                        | Sunlit-forest photo P(fire)   | DSX accuracy   |   DSX false alarms (of 250) |   DSX missed fires (of 250) |
|:------------------------------------------------------------|:------------------------------|:---------------|----------------------------:|----------------------------:|
| 1. UAVs-FFDB + DeepFire only                                | 0.97 (Fire)                   | 61.80%         |                         122 |                          69 |
| 2. + DS hard negatives picked by file name                  | 0.95 (Fire)                   | 90.80%         |                          22 |                          24 |
| 3. + DS no-fire images the model called fire (mining)       | 0.86 (Fire)                   | 91.20%         |                          13 |                          31 |
| 4. + synthetic sun-glare augmentation                       | 0.76 (Fire)                   | 91.00%         |                          12 |                          33 |
| 5. + real sunlight-through-trees photos (Wikimedia Commons) | 0.49 (No Fire)                | 91.20%         |                          12 |                          32 |

Each step is a fully retrained model. Picking look-alikes by file name and mining the model's own mistakes removed most DSX false alarms but hardly moved the sunlit-forest photo, because the training data held almost no such scenes (only 1 of the 16 most similar no-fire training images showed a sun in the trees). A synthetic glare helped a little; real sunlight-through-trees photos fixed it. The price is visible in the last column: as the model became stricter about bright yellow light, it missed more small or faint fires on DSX.

**Environmental risk model** (stratified 75/25 split; model chosen by 5-fold CV on the training part):

*Basic weather (Temperature, RH, Ws, Rain)*

| Model                          | 5-fold CV accuracy (train)   |   5-fold CV F1 | Test accuracy   | Test precision   | Test recall   | Test F1   |
|:-------------------------------|:-----------------------------|---------------:|:----------------|:-----------------|:--------------|:----------|
| Logistic Regression (baseline) | 0.8363 ± 0.0566              |         0.8574 | 78.69%          | 83.87%           | 76.47%        | 80.00%    |
| Decision Tree                  | 0.8416 ± 0.0312              |         0.8608 | 80.33%          | 84.38%           | 79.41%        | 81.82%    |
| Random Forest                  | 0.8470 ± 0.0501              |         0.8664 | 81.97%          | 82.86%           | 85.29%        | 84.06%    |
| Gradient Boosting ✅ selected  | 0.8524 ± 0.0441              |         0.8734 | 85.25%          | 85.71%           | 88.24%        | 86.96%    |

*Weather + FWI components*

| Model                          | 5-fold CV accuracy (train)   |   5-fold CV F1 | Test accuracy   | Test precision   | Test recall   | Test F1   |
|:-------------------------------|:-----------------------------|---------------:|:----------------|:-----------------|:--------------|:----------|
| Logistic Regression (baseline) | 0.9563 ± 0.0217              |         0.9607 | 95.08%          | 96.97%           | 94.12%        | 95.52%    |
| Decision Tree                  | 0.9782 ± 0.0109              |         0.9809 | 95.08%          | 96.97%           | 94.12%        | 95.52%    |
| Random Forest ✅ selected      | 0.9782 ± 0.0109              |         0.9809 | 98.36%          | 97.14%           | 100.00%       | 98.55%    |
| Gradient Boosting              | 0.9782 ± 0.0109              |         0.9809 | 96.72%          | 94.44%           | 100.00%       | 97.14%    |

**Testing:** **43 of 43 automated tests passed, 0 failed** (pytest, run on 2026-12-08 10:38 UTC, 160 s). Details: [docs/testing_report.md](docs/testing_report.md).

## 12. Installation
```bash
# 1. get the project folder, then:
cd ForestGuard-AI
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```
The trained models are included in `models/`, so the app runs without retraining or downloading the image data.

## 13. Execution
```bash
streamlit run app.py               # open http://localhost:8501
```
Re-run the whole pipeline (optional, ~1.5 h on a 4-core CPU):
```bash
python scripts/download_data.py              # datasets -> data/raw, data/environmental
python -m src.data_preprocessing             # checks, grouping, split, EDA
python scripts/add_ds_hard_negatives.py      # adds the DS hard negatives (needs data/downloads/DS.zip)
python scripts/mine_ds_hard_negatives.py     # adds the DS no-fire images the trained model gets wrong
python scripts/add_commons_sunlight.py       # adds Wikimedia Commons sunlight + wildfire photos
python -m src.model_training --arch MobileNetV3Large   # likewise EfficientNetB0, DenseNet121
python scripts/sunlight_fix_history.py --stage NAME=MODEL_PATH   # sunlit-forest check per fix step
python scripts/dsx_challenge_eval.py         # hard-negative challenge test on DSX
python -m src.model_evaluation               # comparison + best-model selection
python -m src.risk_prediction --train        # environmental risk models
python -m src.gradcam                        # Grad-CAM examples
python scripts/cross_dataset_experiment.py   # optional robustness experiment
python scripts/make_diagrams.py              # docs/*.png
python -m pytest tests -v                    # tests
```

## 14. Limitations
- UAVs-FFDB comes from one site with staged stick-pile fires; some "fire incident" frames show unlit piles (label noise), so the model may partly learn "stick pile present". Its No-Fire images are all bare ground.
- DeepFire images come from web searches; quality and true source are mixed.
- No smoke-only, thermal, or real night-time wildfire images. Fire look-alikes (sunsets, glowing clouds, lights, sun through trees) were added as hard negatives, but the model still raises false alarms on some of them (see the DSX table) and misses some very small fires.
- Reducing false alarms cost some fire recall on hard images: DSX missed fires rose while false alarms fell (see the sunlit-forest table). The user's sunlit-forest photo is only just below the threshold with the selected MobileNetV3Large (0.49); EfficientNetB0 is far more confident on it but slower.
- Classification is image-level: no localisation, size estimation or spread prediction.
- The risk model is trained on 244 days from Algeria (2012). Its probability describes similarity to recorded fire days and is not calibrated for other regions. FWI components must be supplied by the user (they need multi-day weather history).
- Grad-CAM shows where the model looked; it does not prove correctness. All values in the app are user-provided, not live sensor data.

## 15. Future scope
Smoke and fire localisation (YOLO / segmentation), thermal cameras, more diverse wildfire datasets, cross-dataset training, satellite hotspot integration (NASA FIRMS), live weather APIs with automatic FWI calculation, TensorFlow Lite deployment on drones/edge devices with SMS alerts, and local calibration with Indian forest-department data.

## References
1. M. N. Mowla, D. Asadi, K. N. Tekeoglu, S. Masum, K. Rabie, "UAVs-FFDB: A high-resolution dataset for advancing forest fire detection and monitoring using unmanned aerial vehicles (UAVs)," *Data in Brief*, vol. 55, 110706, 2024. doi:10.1016/j.dib.2024.110706
2. A. Khan, "Dataset for Forest Fire Detection," Mendeley Data, V1, 2020. doi:10.17632/gjmr63rz2r.1
3. F. Abid, "Algerian Forest Fires," UCI Machine Learning Repository, 2019. doi:10.24432/C5KW4N
4. M. Aarich, A. Rouijel, A. Amine, "Deep Learning Approaches for Forest Fires Detection and Prediction using satellite Images," *Procedia Computer Science*, vol. 251, pp. 758-763, 2024. doi:10.1016/j.procs.2024.11.181
5. M. Tan, Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," ICML 2019.
6. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," CVPR 2016.
7. A. Howard et al., "Searching for MobileNetV3," ICCV 2019.
8. G. Huang, Z. Liu, L. van der Maaten, K. Q. Weinberger, "Densely Connected Convolutional Networks," CVPR 2017.
9. R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," ICCV 2017.
10. C. E. Van Wagner, "Development and Structure of the Canadian Forest Fire Weather Index System," Canadian Forestry Service, Forestry Technical Report 35, 1987.
11. Zhong, Liang, He, Yi, "DS and DSX: Multi-Scenario Fire Classification Datasets with a Hard-Negative Confusor Challenge Set," Zenodo, 2026. doi:10.5281/zenodo.24358401
12. Wikimedia Commons contributors, photos listed with author and license in `docs/commons_attribution.md`.
