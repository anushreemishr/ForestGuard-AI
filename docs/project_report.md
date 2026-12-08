# ForestGuard AI: Intelligent Forest Fire Detection and Environmental Risk Prediction System Using Deep Learning and Machine Learning

**B.Tech (Computer Science and Engineering - Artificial Intelligence) Final-Year Major Project Report**

Student: ____________________  Roll No.: __________  Guide: ____________________
Department of CSE-AI, ____________________ (Institute)  Academic Year 2026-27

> Every experimental number in this report was produced by the project code and inserted automatically from the result files (`outputs/`, `models/model_config.json`). Nothing was typed in by hand.

---

## Abstract
Forest fires cause major ecological and economic losses, and early detection is essential. This project presents **ForestGuard AI**, a system with two independent prediction modules and an explainability module, integrated in a Streamlit web application. Module A classifies forest images as *Fire* or *No Fire* using transfer learning. Four ImageNet-pretrained CNNs (MobileNetV3Large, EfficientNetB0, DenseNet121) were trained on 11,014 real images: UAVs-FFDB (drone images, 2024), DeepFire (forest photographs) a subset of DS that adds fire look-alikes (sunsets, glowing clouds, lights) as hard negatives, DS images found by hard-negative mining, and 1,161 Wikimedia Commons photos of sunlight shining through trees and of wildfires. Near-duplicate drone frames were grouped and kept within one split to prevent data leakage, and the best model was selected using validation data only. The selected **MobileNetV3Large** achieved **98.60% accuracy**, 98.98% precision, 98.22% recall and 98.60% F1-score for the Fire class on an independent test set of 1575 images. Module B estimates environmental fire risk from weather data using models trained on the UCI Algerian Forest Fires dataset. Gradient Boosting reached 85.25% test accuracy with four basic weather inputs, and Random Forest reached 98.36% when Fire Weather Index components were added. Module C uses Grad-CAM to visualise the image regions behind each decision. Models trained without hard negatives called about half of all sunsets and glowing clouds "Fire"; on the independent DSX challenge set of fire look-alikes, adding hard negatives raised accuracy from about 60 % to about 90 %. A user photo of sunbeams in a forest (P(fire) 0.97 with the baseline model) was only fixed (0.49) after real sunlit-forest photos were added; fewer false alarms came at the cost of some missed small fires. A cross-dataset experiment and an analysis of dataset limitations show where the reported accuracy may not carry over to new environments.

**Keywords:** forest fire detection, transfer learning, EfficientNet, ResNet, MobileNet, DenseNet, Grad-CAM, data leakage, random forest, fire weather index, Streamlit.

---

## 1. Introduction
Forests cover about a third of the Earth's land and store large amounts of carbon, regulate water and hold most terrestrial biodiversity. Wildfires, increasingly frequent with rising temperatures and longer dry seasons, destroy habitats, threaten settlements and release greenhouse gases. Traditional detection (watch-towers, patrols, public reports) depends on human attention and is slow at night and in remote areas. Advances in computer vision make it possible to analyse images from fixed cameras and unmanned aerial vehicles (UAVs) automatically, while machine learning on weather data can indicate days of elevated fire danger.

This project builds a complete, honestly evaluated system that combines both ideas. Its emphasis is on correct methodology: real public datasets, leakage-free evaluation, model selection without touching the test data, and clear statements of what the system can and cannot do.

## 2. Literature Review
*(Only works the author has verified are cited. Extend this section with papers you read yourself.)*

- **Aarich, Rouijel and Amine (2024)** review deep-learning approaches to forest-fire detection and prediction from satellite images. They survey CNN-based classifiers, object detectors and segmentation networks, describe commonly used satellite datasets, and compare the reported performance of different methods for fire and smoke detection. Their review motivates CNN-based detection and highlights that dataset choice strongly affects reported accuracy.
- **Mowla et al. (2024)** introduced **UAVs-FFDB**, a dataset of 1,653 drone images (plus 15,560 augmented images) of a forest area in Adana, Turkey, captured at 5-15 m altitude in pre-evening and evening light, with four classes and XML fire annotations. It provides real UAV imagery rather than internet photos, but from a single site.
- **Khan et al.** released the **DeepFire** forest fire dataset (1,900 web-collected forest images, balanced) on Mendeley Data, used for binary fire / no-fire classification.
- **Abid and Izeboudjen (2020)** studied fire prediction in Algeria with decision trees on the **Algerian Forest Fires** dataset (UCI), combining weather observations with Canadian Fire Weather Index (FWI) components.
- **Architectures:** ResNet (He et al., 2016) introduced residual connections; DenseNet (Huang et al., 2017) dense connectivity; MobileNetV3 (Howard et al., 2019) efficient mobile blocks found by architecture search; EfficientNet (Tan and Le, 2019) compound scaling.
- **Explainability:** Grad-CAM (Selvaraju et al., 2017) produces class-discriminative heatmaps from the gradients of the last convolutional layer.
- **Fire danger rating:** the Canadian FWI system (Van Wagner, 1987) turns daily weather into fuel-moisture codes (FFMC, DMC, DC) and behaviour indices (ISI, BUI, FWI).

**Research gap addressed:** many student and published CNN fire classifiers split video/drone frames randomly, so near-identical frames appear in both training and test sets and accuracy is overstated. This project groups near-duplicates before splitting, selects models on validation data, adds a cross-dataset test, and measures and reduces false alarms on fire look-alikes (sunsets, glowing clouds, lights) with hard-negative training data, hard-negative mining, a sun-glare augmentation and a separate challenge test set (DSX).

## 3. Problem Statement
Design and implement a system that (i) detects visible fire in a forest image with high recall, (ii) estimates how fire-conducive given environmental conditions are using a model trained on real labelled data, (iii) explains its image decisions, and (iv) presents everything in an easy-to-use web dashboard. All performance claims must come from an independent test set that never influenced training or model selection.

## 4. Objectives
1. Collect and document suitable public image and environmental datasets.
2. Build a leakage-safe preprocessing and splitting pipeline.
3. Train and compare at least four pretrained CNN architectures with transfer learning and fine-tuning.
4. Select the best model using validation performance with emphasis on fire recall.
5. Reach ≥ 90 % independent test accuracy if achievable, and report the true value.
6. Train and evaluate ML models for environmental fire risk.
7. Implement Grad-CAM explanations.
8. Build and test a Streamlit application integrating all modules.

## 5. Existing System
| Approach | Limitations |
|---|---|
| Watch-towers, patrols, public phone reports | Slow, subjective, limited coverage, poor at night |
| Point sensors (smoke, temperature, gas) | Need dense deployment and power; short range; false alarms |
| Satellite hotspot products (MODIS/VIIRS) | Revisit time of hours; ~375 m-1 km pixels; clouds |
| Hand-crafted colour/motion rules on video | Confused by sunsets, lights and red objects; need manual tuning |
| CNN classifiers in many prior works | Often evaluated on random frame splits (leakage), single datasets, no explanation |
| Fire danger tables | Generic thresholds, not learned from local fire records |

## 6. Proposed System
ForestGuard AI has four modules:
- **Module A - Fire detection:** a CNN chosen among four transfer-learning candidates, trained on two complementary datasets, returning Fire / No Fire with a confidence score.
- **Module B - Environmental risk:** ML pipelines trained on the Algerian Forest Fires data; two input levels (4 basic weather variables, or weather + 6 FWI components); output category Low / Moderate / High with contributing factors.
- **Module C - Explainable AI:** Grad-CAM heatmaps for every image prediction.
- **Module D - Web application:** a five-page Streamlit dashboard (Home, Fire Detection, Environmental Risk, Model Performance, About).

Advantages: automatic and fast (≈160 ms per image on a laptop CPU), measured on leakage-free test data, explainable, modular, runs without a GPU.

## 7. System Requirements
**Hardware (used):** laptop with an Intel Core i5-11400H (6 cores / 12 threads), 8 GB RAM and an NVIDIA GeForce RTX 2050 (4 GB). The CNNs were trained on the GPU under WSL2 Ubuntu, because TensorFlow ≥ 2.11 has no GPU support on native Windows. Inference times were measured on the CPU (batch size 1). **Minimum to run the app:** any dual-core CPU, 4 GB RAM, ~1 GB disk.
**Software:** Python 3.10-3.13; TensorFlow 2.22 / Keras 3.16; scikit-learn 1.9; Pandas 3.0; NumPy 2.5; OpenCV 5.1; Pillow 13; Matplotlib 3.11; Streamlit 1.68; Joblib; pytest; a modern web browser. OS: Linux, Windows or macOS.

## 8. System Architecture
![System architecture](architecture.png)

The user interacts only with the Streamlit interface. The image pipeline is: upload → validation and loading → RGB conversion and resizing to 224×224 → architecture-specific `preprocess_input` → CNN → P(Fire) → Fire/No Fire + confidence → Grad-CAM → dashboard. The environmental pipeline is: input form → range validation → imputer + scaler → ML model → probability → risk category + factor explanation → dashboard. Trained models and their configuration are loaded from `models/`. Pre-computed evaluation figures come from `outputs/`.

![Workflow](workflow.png)

![Data flow](data_flow.png)

## 9. Dataset Description
### 9.1 Image datasets
| Property | UAVs-FFDB (raw) | DeepFire |
|---|---|---|
| Source | Mendeley Data, doi:10.17632/5m98kvdkyt (v3) | Mendeley Data, doi:10.17632/gjmr63rz2r.1 |
| Licence | CC BY 4.0 | CC BY 4.0 |
| Images | 1,643 PNG | 1,900 JPG |
| Original classes | Pre-evening fire incident 791, Evening fire incident 354, Pre-evening forest condition 212, Evening forest condition 286 | fire 950, nofire 950 |
| Binary mapping | Fire 1,145 / No Fire 498 | Fire 950 / No Fire 950 |
| Resolution | 353×314 to 640×480 (most 640×480) | 250×250 |
| Capture | S500 quadcopter + Raspberry Pi Camera V2, 5-15 m, 3 fps, Adana (Turkey) | collected via web search engines and cropped by the authors |
| Limitations | one site; staged stick-pile fires; some fire-class frames show unlit piles; paper says 222 pre-evening forest images but the archive holds 212 | web images of mixed quality and origin |

Combined: **11,014 images, 5,493 Fire and 5,521 No Fire** (the UAVs-FFDB + DeepFire part alone is 3,543 images, ratio 1.45:1; the DS images are balanced). Added for fire look-alikes: DS hard negatives picked by file name (4,827 images), 1,483 DS images found by hard-negative mining (the trained model scored all 12,668 unused DS no-fire images and called 475 of them "Fire"), and 961 Wikimedia Commons photos of sunlight through trees plus 200 Commons wildfire photos (CC0 / public domain / CC BY / CC BY-SA; credits in `docs/commons_attribution.md`). The authors' augmented UAVs-FFDB images were deliberately not used, because augmented copies of a test image in the training set would leak information.

### 9.2 Environmental dataset
UCI Algerian Forest Fires (id 547, doi:10.24432/C5KW4N, CC BY 4.0): 244 daily observations, June-September 2012, 122 from Bejaia and 122 from Sidi-Bel Abbes. 138 days labelled *fire*, 106 *not fire*. Features: Temperature at noon (22-42 °C), relative humidity (21-90 %), wind speed (6-29 km/h), rain (0-16.8 mm), FFMC, DMC, DC, ISI, BUI and FWI. The target says whether a forest fire occurred that day, so it supports a "fire-conducive conditions" interpretation; it is not a forecast of individual fires.

## 10. Data Preprocessing
1. **Extraction and inventory** of every file with source, original class, binary label, size and colour mode (495 UAV images are RGBA).
2. **Corruption check** with `PIL.Image.verify()` plus a full decode: 0 corrupted files.
3. **Exact duplicates** (MD5): 14 files.
4. **Near-duplicates:** MobileNetV3-Small ImageNet embeddings (no labels used) found 25,855 pairs with cosine similarity ≥ 0.95. We checked that the evening UAV subsets are stored in flight order (neighbouring frame correlation ≈ 0.75 vs ≈ 0.3 for random pairs) while pre-evening subsets are not.
5. **Grouping:** evening subsets → contiguous 30-frame (10 s) chunks; other images → average-linkage agglomerative clustering (cosine distance 0.08, no chaining); identical files forced together. Result: 8,570 groups (largest 124 images); no group mixes labels.
6. **Stratified group split (70/15/15)**, stratified by source × label, seed 42:

| Split   |   Fire |   No Fire |   Total |
|:--------|-------:|----------:|--------:|
| train   |   3921 |      3944 |    7865 |
| val     |    785 |       789 |    1574 |
| test    |    787 |       788 |    1575 |

7. **Resizing** to 224×224 (bilinear) and **RGB conversion**; stored as PNG.
8. **Label encoding:** No Fire = 0, Fire = 1.
9. **Normalisation:** done per architecture at training and inference time (Section 13.3).
10. **Leakage tests** (automated): no group and no identical file in two splits; augmentation only on training batches.

## 11. Exploratory Data Analysis
![Class distribution](../outputs/dataset_analysis/class_distribution.png)
![UAV classes](../outputs/dataset_analysis/uav_original_classes.png)
![Dimensions](../outputs/dataset_analysis/image_dimensions.png)
![Brightness](../outputs/dataset_analysis/brightness_distribution.png)
![Samples](../outputs/dataset_analysis/sample_images.png)

Observations: (i) the classes are now nearly balanced (the UAVs-FFDB + DeepFire part alone is 1.45:1), remaining imbalance handled with class weights; (ii) UAV evening fire images are dark with a bright red glow, while pre-evening images are bright grey-green ground; (iii) DeepFire is more varied (smoke, mountains, flowers, snow); (iv) UAV No-Fire images contain no stick piles at all, which creates a possible shortcut (see Limitations).

## 12. Environmental data EDA
![Feature distributions](../outputs/environmental/feature_distributions.png)
![Correlation](../outputs/environmental/correlation_matrix.png)

Fire days have higher temperature, lower humidity, almost no rain and much higher FFMC, ISI and FWI. FWI components are strongly inter-correlated.

## 13. Deep Learning Methodology
### 13.1 Transfer learning
Each candidate uses the ImageNet backbone without its classifier, followed by GlobalAveragePooling2D → Dropout(0.3) → Dense(1, sigmoid). The output is P(Fire); Fire if P ≥ 0.5.

![Model architecture](model_architecture.png)

### 13.2 Two-stage training
| Setting | Stage 1 (head) | Stage 2 (fine-tuning) |
|---|---|---|
| Trainable | new head only | head + last 30-40 backbone layers (BatchNorm frozen) |
| Optimiser / LR | Adam 1e-3 | Adam 1e-5 |
| Max epochs | 8 | 6 |
| Callbacks | EarlyStopping(val_loss, patience 2, restore best) + ModelCheckpoint | same |
| Loss | binary cross-entropy with class weights (No Fire 1.22, Fire 0.85) | same |
| Batch | 32 | 32 |

### 13.3 Architecture-specific preprocessing
EfficientNetB0 and MobileNetV3 take raw 0-255 pixels (rescaling is inside the network); ResNet50 uses "caffe" preprocessing (RGB→BGR, ImageNet mean subtraction); DenseNet121 uses "torch" preprocessing (scale to 0-1, ImageNet mean/std). The correct function is stored in `model_config.json` and applied identically at inference.

### 13.4 Augmentation (training only)
Horizontal flip, rotation ±0.05 turn (±18°), zoom ±10 %, translation ±5 %, brightness ±15 %, and a synthetic sun glare (bright core, warm halo, light rays) painted on 35 % of training images of both classes. These preserve the label; the glare is applied to fire and no-fire images alike so that it cannot become a shortcut for either class. Colour/hue changes were avoided because flame colour is a key cue. Validation and test images are never augmented.

### 13.5 Model selection rule
Among the models whose validation fire-F1 is within 1 percentage point of the best, choose the one with the highest validation fire recall; break ties by lower CPU latency. The test split plays no role.

## 14. Comparative Model Analysis
| Model            | Val Acc   | Val F1 (Fire)   | Test Acc   | Test Precision (Fire)   | Test Recall (Fire)   | Test F1 (Fire)   |   Test ROC-AUC |   Missed fires (test) |   False alarms (test) |   Params (M) |   Model size (MB) |   Train time (min) |   Inference (ms/img, CPU) |
|:-----------------|:----------|:----------------|:-----------|:------------------------|:---------------------|:-----------------|---------------:|----------------------:|----------------------:|-------------:|------------------:|-------------------:|--------------------------:|
| MobileNetV3Large | 97.40%    | 97.39%          | 98.60%     | 98.98%                  | 98.22%               | 98.60%           |         0.9979 |                    14 |                     8 |          3   |              29.3 |               19.9 |                     160.2 |
| EfficientNetB0   | 97.08%    | 97.07%          | 97.59%     | 97.59%                  | 97.59%               | 97.59%           |         0.9957 |                    19 |                    19 |          4.1 |              33.4 |               19.3 |                     310.3 |
| DenseNet121      | 95.49%    | 95.51%          | 96.19%     | 97.15%                  | 95.17%               | 96.15%           |         0.9941 |                    38 |                    22 |          7   |              36.2 |               36.7 |                     415.2 |

![Test metrics](../outputs/model_comparison/test_metrics_comparison.png)
![Speed vs F1](../outputs/model_comparison/speed_vs_f1.png)
![Curves](../outputs/model_comparison/training_curves_all.png)

**Selected model: MobileNetV3Large.** **MobileNetV3Large.** Rule: highest validation fire-recall among models within 1 pp of best validation fire-F1 (test set not used). On validation it reached 97.40% accuracy and 97.58% fire recall. Then, only for reporting, it scored 98.60% accuracy, 98.22% fire recall and 98.60% fire F1 on the independent test set. It is 29.3 MB with 3.00 M parameters, 160 ms per image on CPU.

## 15. Environmental Risk Assessment
**Cleaning:** a single malformed record (`14.6 9` in the DC column) was repaired to DC = 14.6, ISI = 9; no missing values remained. Date and region were excluded from the features so the model does not memorise the calendar or the location.
**Split:** stratified 75/25 (183 train / 61 test days). **Pipelines:** median imputer → standard scaler → classifier (Logistic Regression baseline, Decision Tree depth 4, Random Forest 300 trees, Gradient Boosting). **Selection:** best mean F1 in 5-fold stratified cross-validation on the training part.

*Feature set 1 - basic weather (Temperature, RH, Ws, Rain):*

| Model                          | 5-fold CV accuracy (train)   |   5-fold CV F1 | Test accuracy   | Test precision   | Test recall   | Test F1   |
|:-------------------------------|:-----------------------------|---------------:|:----------------|:-----------------|:--------------|:----------|
| Logistic Regression (baseline) | 0.8363 ± 0.0566              |         0.8574 | 78.69%          | 83.87%           | 76.47%        | 80.00%    |
| Decision Tree                  | 0.8416 ± 0.0312              |         0.8608 | 80.33%          | 84.38%           | 79.41%        | 81.82%    |
| Random Forest                  | 0.8470 ± 0.0501              |         0.8664 | 81.97%          | 82.86%           | 85.29%        | 84.06%    |
| Gradient Boosting ✅ selected  | 0.8524 ± 0.0441              |         0.8734 | 85.25%          | 85.71%           | 88.24%        | 86.96%    |

*Feature set 2 - weather + FWI components:*

| Model                          | 5-fold CV accuracy (train)   |   5-fold CV F1 | Test accuracy   | Test precision   | Test recall   | Test F1   |
|:-------------------------------|:-----------------------------|---------------:|:----------------|:-----------------|:--------------|:----------|
| Logistic Regression (baseline) | 0.9563 ± 0.0217              |         0.9607 | 95.08%          | 96.97%           | 94.12%        | 95.52%    |
| Decision Tree                  | 0.9782 ± 0.0109              |         0.9809 | 95.08%          | 96.97%           | 94.12%        | 95.52%    |
| Random Forest ✅ selected      | 0.9782 ± 0.0109              |         0.9809 | 98.36%          | 97.14%           | 100.00%       | 98.55%    |
| Gradient Boosting              | 0.9782 ± 0.0109              |         0.9809 | 96.72%          | 94.44%           | 100.00%       | 97.14%    |

Most important features - basic: Rain (0.50), Temperature (0.32), RH (0.15); with FWI: FFMC (0.33), ISI (0.28), FWI (0.19).
Selected-model test confusion matrices ([[TN, FP], [FN, TP]]): basic [[22, 5], [4, 30]], FWI [[26, 1], [0, 34]].

![CM weather](../outputs/environmental/confusion_matrix_weather.png) ![CM fwi](../outputs/environmental/confusion_matrix_weather_fwi.png)

**Risk categories:** P < 0.33 → Low, 0.33 ≤ P < 0.66 → Moderate, P ≥ 0.66 → High. P is the model's probability that the conditions resemble a recorded fire day in this dataset. The app also explains each input by comparing it with the median value on fire days and no-fire days, warns when an input is outside the training range, and rejects physically impossible inputs.

## 16. Explainable AI (Grad-CAM)
Grad-CAM uses the last convolutional layer (`activation_19`, 7×7 feature maps). For the predicted class score y it computes ∂y/∂A_k for every feature map A_k, averages the gradients spatially to get weights α_k, forms ReLU(Σ_k α_k A_k), normalises it to [0, 1], upsamples it to 224×224 and overlays it with a JET colour map.

![Grad-CAM](../outputs/gradcam/gradcam_examples.png)

Grad-CAM shows which regions influenced the decision. It does not prove that the decision is correct, but it can reveal shortcuts (e.g. attention on stick piles rather than flames).

## 17. Implementation
| File | Responsibility |
|---|---|
| `src/config.py` | relative paths, constants, class mappings |
| `src/data_preprocessing.py` | inventory, corruption/duplicate checks, grouping, split, resizing, EDA |
| `src/model_training.py` | model building, tf.data pipeline, augmentation, two-stage training, metrics, latency |
| `src/model_evaluation.py` | metrics, comparison table, plots, validation-based selection, `model_config.json` |
| `src/fire_detection.py` | safe image loading, preprocessing by architecture, prediction |
| `src/gradcam.py` | Grad-CAM computation and overlay |
| `src/risk_prediction.py` | Algerian data loader/cleaner, model comparison, risk inference with validation and explanations |
| `app.py` | Streamlit dashboard with cached model loading and error handling |
| `scripts/*` | data download with checksums, diagrams, cross-dataset experiment, notebooks, documentation rendering |
| `tests/*` | pytest suites for data, models, risk module and app |

The app uses `st.cache_resource` to load the CNN once, a forest-green dark theme, metric cards, coloured result panels, and a sample picker with held-out test images for demonstrations.

## 18. Results and Discussion
**Image classifier (MobileNetV3Large, independent test set, 1575 images):** accuracy 98.60%, precision 98.98%, recall 98.22%, F1 98.60%, ROC-AUC 0.9979. Confusion matrix: TN 780, FP 8, FN 14, TP 773. Validation accuracy was 97.40%. Training ran for 8 + 6 epochs (stage 1 + stage 2).

![Confusion matrix](../outputs/evaluation/confusion_matrix_test.png)
![History](../outputs/evaluation/training_history_best.png)

Per test subset:

| Test subset   |   Images | Accuracy   | Fire recall   | Fire precision   | Confusion matrix [[TN,FP],[FN,TP]]   |
|:--------------|---------:|:-----------|:--------------|:-----------------|:-------------------------------------|
| Commons       |      166 | 98.19%     | 96.55%        | 93.33%           | [[135, 2], [1, 28]]                  |
| DS            |      902 | 97.89%     | 97.16%        | 98.67%           | [[438, 6], [13, 445]]                |
| DeepFire      |      272 | 100.00%    | 100.00%       | 100.00%          | [[136, 0], [0, 136]]                 |
| UAVs-FFDB     |      235 | 100.00%    | 100.00%       | 100.00%          | [[71, 0], [0, 164]]                  |

**90 % target:** met - the selected model reached 98.60% on the independent test set. Test accuracy of all 3 candidates ranged from 96.19% to 98.60%.

**Cross-dataset generalisation (EfficientNetB0, stage-1 training only):**

| Trained on   | Same-dataset test acc   | Tested on (unseen dataset)   | Accuracy   | Fire recall   | No-Fire recall (specificity)   |
|:-------------|:------------------------|:-----------------------------|:-----------|:--------------|:-------------------------------|
| DeepFire     | 98.90%                  | UAVs-FFDB                    | 89.35%     | 93.36%        | 80.12%                         |
| UAVs-FFDB    | 100.00%                 | DeepFire                     | 72.32%     | 45.79%        | 98.84%                         |

Result: trained on DeepFire: 98.90% on its own test images vs 89.35% on UAVs-FFDB; trained on UAVs-FFDB: 100.00% on its own test images vs 72.32% on DeepFire. Accuracy drops clearly on a dataset the model has never seen, so the main test score is valid for images similar to these two datasets, not a guarantee for every real forest camera.

**Fire look-alikes: hard-negative challenge test (DSX).** DSX (500 images, 250 fire / 250 no fire; Zenodo doi:10.5281/zenodo.24358401) contains small or unobvious fires and fire-like confusors such as sunsets, glowing clouds, lamps and red objects. It was never used for training or model selection; 207 DS images that were near-duplicates of DSX images were removed before training (and further near-duplicates in the mining and Commons steps). Baseline models (UAVs-FFDB + DeepFire only) vs the final models:

| Model            | DSX accuracy before   | DSX accuracy after   |   False alarms before (of 250) |   False alarms after (of 250) |   Missed fires before (of 250) |   Missed fires after (of 250) |
|:-----------------|:----------------------|:---------------------|-------------------------------:|------------------------------:|-------------------------------:|------------------------------:|
| MobileNetV3Large | 61.80%                | 91.20%               |                            122 |                            12 |                             69 |                            32 |
| EfficientNetB0   | 66.20%                | 92.80%               |                            122 |                             9 |                             47 |                            27 |
| DenseNet121      | 59.00%                | 87.40%               |                            122 |                            18 |                             83 |                            45 |

ResNet50 is not in the final comparison: fine-tuning it on the larger dataset ran out of the 4 GB GPU memory three times (batch 32 and 16 with XLA, batch 32 without XLA), so the final model was selected among the other three. On the earlier, smaller dataset it scored like the others; on DSX it had the same false-alarm problem (116 of 250).

The models trained only on UAVs-FFDB + DeepFire learned the shortcut "bright orange/yellow glow = fire". Adding fire-like negatives removed most of these false alarms, and the models also found more of the small fires.

**Sunlit-forest false alarm.** After the first DS hard negatives, a user photo of sunbeams shining through a forest was still classified as Fire; Grad-CAM showed the model attending to the sun. The photo (`assets/user_checks/sunlight_forest_nofire.png`) was kept out of training and used only as a check. Each further step was a full retraining of MobileNetV3Large:

| Step                                                        | Sunlit-forest photo P(fire)   | DSX accuracy   |   DSX false alarms (of 250) |   DSX missed fires (of 250) |
|:------------------------------------------------------------|:------------------------------|:---------------|----------------------------:|----------------------------:|
| 1. UAVs-FFDB + DeepFire only                                | 0.97 (Fire)                   | 61.80%         |                         122 |                          69 |
| 2. + DS hard negatives picked by file name                  | 0.95 (Fire)                   | 90.80%         |                          22 |                          24 |
| 3. + DS no-fire images the model called fire (mining)       | 0.86 (Fire)                   | 91.20%         |                          13 |                          31 |
| 4. + synthetic sun-glare augmentation                       | 0.76 (Fire)                   | 91.00%         |                          12 |                          33 |
| 5. + real sunlight-through-trees photos (Wikimedia Commons) | 0.49 (No Fire)                | 91.20%         |                          12 |                          32 |

Mining the model's own errors and the glare augmentation reduced DSX false alarms but hardly moved this photo, because the training data contained almost no sunlit-forest scenes (1 of the 16 most similar no-fire training images showed a sun in the trees). Real photos of this scene type fixed it. The trade-off is visible in the missed-fire column: as the model became stricter about bright yellow light, it missed more small or faint fires. With the selected model the photo is only just below the 0.5 threshold; EfficientNetB0, trained on the same data, gives it a much lower fire probability but is about twice as slow.

**Discussion.** The very high in-distribution accuracy is genuine (the test images were never used for training or selection, and near-duplicates were kept on one side of the split), but it reflects how separable these two datasets are: UAVs-FFDB frames come from one site with staged fires and uniform backgrounds, and DeepFire fire images usually show large, obvious flames. The cross-dataset results are a better guide to performance in a new environment. The environmental model shows that basic weather alone gives moderate accuracy (85.25%), while FWI components, which summarise several days of drying, are much more informative (98.36%). The test split contains only 61 days, so these percentages have a wide uncertainty (one day ≈ 1.6 points).

## 19. Testing
**43 of 43 automated tests passed, 0 failed** (pytest, run on 2026-12-08 10:38 UTC, 160 s). The full test-case table is in `docs/testing_report.md`. Tests cover dataset loading, class mapping, corruption handling, split integrity and leakage, preprocessing, model saving/loading, prediction validity and determinism, reproducibility of the reported test accuracy, Grad-CAM output, risk-model valid/invalid inputs, and application start-up, navigation, image prediction and risk assessment (Streamlit AppTest).

## 20. Limitations
1. Image data come from one UAV site with staged fires plus web photos; no smoke-only, thermal or night-time wildfire images. Fire look-alikes were added from DS and Wikimedia Commons, but some sunsets and lights are still misclassified, and fewer false alarms came with more missed small fires (see the DSX results).
2. Some UAVs-FFDB "fire incident" frames show unlit stick piles (label noise); UAV No-Fire images contain no piles, so the model may partly use the presence of a pile as a cue.
3. Image-level classification only: no localisation, fire size, time of ignition or spread prediction.
4. Risk model trained on 244 days from two Algerian regions in 2012; probabilities are not calibrated for Indian or other forests; FWI inputs need multi-day weather histories that users must obtain elsewhere.
5. Grad-CAM heatmaps are coarse (7×7) and explain, not validate, predictions.
6. All app inputs are user-supplied; no live sensors or weather feeds.

## 21. Conclusion
ForestGuard AI shows that transfer learning with a properly controlled evaluation can detect visible forest fire very accurately on held-out images from known sources (MobileNetV3Large: 98.60% test accuracy, 98.22% fire recall). Its accuracy on a different dataset is lower, which shows the importance of diverse training data. A separate weather-based model provides an interpretable fire-risk indicator, with clear gains when Fire Weather Index components are available. All modules are combined in a tested, explainable Streamlit application that runs on an ordinary CPU.

## 22. Future Scope
- Fire and smoke localisation with object detection / segmentation (e.g. YOLO, U-Net) using UAVs-FFDB's XML annotations.
- Larger and more diverse training data (FLAME, wildfire camera networks, thermal imagery) and domain-adaptation techniques.
- Satellite integration: NASA FIRMS hotspots, Sentinel-2 burned-area and vegetation-moisture indices (NDVI, NDMI).
- Live weather APIs with automatic FWI computation, and calibration on local fire records (e.g. Forest Survey of India).
- Edge deployment (TensorFlow Lite, MobileNetV3) on drones or tower cameras with SMS/app alerts and human verification.
- Temporal models on video sequences to reduce false alarms.

## 23. References
1. M. N. Mowla, D. Asadi, K. N. Tekeoglu, S. Masum, K. Rabie, "UAVs-FFDB: A high-resolution dataset for advancing forest fire detection and monitoring using unmanned aerial vehicles (UAVs)," *Data in Brief*, vol. 55, 110706, 2024. doi:10.1016/j.dib.2024.110706
2. M. Aarich, A. Rouijel, A. Amine, "Deep Learning Approaches for Forest Fires Detection and Prediction using satellite Images," *Procedia Computer Science*, vol. 251, pp. 758-763, 2024. doi:10.1016/j.procs.2024.11.181
3. A. Khan, "Dataset for Forest Fire Detection," Mendeley Data, V1. doi:10.17632/gjmr63rz2r.1
4. F. Abid, "Algerian Forest Fires," UCI Machine Learning Repository, 2019. doi:10.24432/C5KW4N
5. F. Abid, N. Izeboudjen, "Predicting Forest Fire in Algeria Using Data Mining Techniques: Case Study of the Decision Tree Algorithm," in *Advanced Intelligent Systems for Sustainable Development (AI2SD'2019)*, AISC, Springer, 2020.
6. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," CVPR, 2016.
7. G. Huang, Z. Liu, L. van der Maaten, K. Q. Weinberger, "Densely Connected Convolutional Networks," CVPR, 2017.
8. A. Howard et al., "Searching for MobileNetV3," ICCV, 2019.
9. M. Tan, Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," ICML, 2019.
10. R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," ICCV, 2017.
11. J. Deng et al., "ImageNet: A Large-Scale Hierarchical Image Database," CVPR, 2009.
12. C. E. Van Wagner, "Development and Structure of the Canadian Forest Fire Weather Index System," Canadian Forestry Service, Forestry Technical Report 35, 1987.
13. F. Chollet et al., Keras; M. Abadi et al., TensorFlow; F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR 12, 2011.
