# ForestGuard AI - Presentation Outline (15 slides)

Speaking time ≈ 12-15 minutes (about 1 minute per slide). Images referenced are in the project folder.

---

### Slide 1 - Title
- **ForestGuard AI: Intelligent Forest Fire Detection and Environmental Risk Prediction System Using Deep Learning and Machine Learning**
- Name, roll number, guide, department, institute, year
- Visual: app home-page screenshot or `assets/samples/test_deepfire_fire_1.jpg`

### Slide 2 - Introduction
- Forests: biodiversity, carbon storage, livelihoods
- Wildfires are growing in frequency and intensity; early detection limits damage
- AI can watch camera/drone images 24×7 and flag dangerous weather
- Say: "Our system answers two separate questions - is there fire in this image, and are conditions fire-prone?"

### Slide 3 - Problem Statement
- Manual detection is slow and has limited coverage
- Many AI demos report inflated accuracy because near-identical video frames leak into the test set
- Goal: an accurate, honestly evaluated, explainable detection + risk system that runs on a normal laptop

### Slide 4 - Objectives
1. Compare 4 pretrained CNNs for Fire / No Fire
2. Leakage-safe split and independent test evaluation; target ≥ 90 %
3. ML-based environmental risk from real labelled data
4. Grad-CAM explanations
5. Streamlit dashboard + automated tests

### Slide 5 - Literature Review
- Aarich et al. 2024 - review of deep learning for fire detection/prediction from satellite images
- Mowla et al. 2024 - UAVs-FFDB drone dataset (used here)
- Abid & Izeboudjen 2020 - decision trees on Algerian forest-fire weather data (used here)
- Architectures: ResNet (2016), DenseNet (2017), MobileNetV3 (2019), EfficientNet (2019); Grad-CAM (2017)
- Gap: frame-level leakage, single-dataset testing, no explanations

### Slide 6 - Existing System
- Watch-towers/patrols; point sensors; satellite hotspots (hours of delay, coarse pixels); colour-rule video systems (false alarms)
- Table: approach vs limitation (from report Section 5)

### Slide 7 - Proposed System
- Module A: CNN fire detection with confidence
- Module B: ML environmental risk (Low / Moderate / High)
- Module C: Grad-CAM
- Module D: Streamlit dashboard
- Key idea: separate tasks, honest evaluation

### Slide 8 - System Architecture
- Visual: `docs/architecture.png`
- Walk through the image pipeline (top) and the risk pipeline (bottom)

### Slide 9 - Dataset Description
- UAVs-FFDB: 1,643 drone images, 4 classes → Fire 1,145 / No Fire 498 (Mendeley, CC BY 4.0)
- DeepFire: 1,900 forest images, 950 / 950 (Mendeley, CC BY 4.0)
- Fire look-alikes: DS hard negatives + hard-negative mining (Zenodo, CC BY 4.0); 961 sunlight-through-trees + 200 wildfire photos (Wikimedia Commons)
- DSX: 500 hard images, test only
- Total 11,014 images · 0 corrupt · 14 exact duplicates
- UCI Algerian Forest Fires: 244 days, 138 fire / 106 not fire, 10 weather/FWI features
- Visual: `outputs/dataset_analysis/sample_images.png`, `class_distribution.png`

### Slide 10 - Methodology
- Leakage control: near-duplicate grouping → 8,570 groups → group split 7,865 / 1,574 / 1,575
- Transfer learning: frozen backbone → fine-tune top layers; augmentation on training batches only; class weights; EarlyStopping
- Model selection on VALIDATION; test used once
- Visual: `docs/workflow.png`, `docs/model_architecture.png`

### Slide 11 - Model Comparison
| Model            | Test Acc   | Test Precision (Fire)   | Test Recall (Fire)   | Test F1 (Fire)   |   Inference (ms/img, CPU) |   Model size (MB) |
|:-----------------|:-----------|:------------------------|:---------------------|:-----------------|--------------------------:|------------------:|
| MobileNetV3Large | 98.60%     | 98.98%                  | 98.22%               | 98.60%           |                       160 |                29 |
| EfficientNetB0   | 97.59%     | 97.59%                  | 97.59%               | 97.59%           |                       310 |                33 |
| DenseNet121      | 96.19%     | 97.15%                  | 95.17%               | 96.15%           |                       415 |                36 |

- Selected: **MobileNetV3Large** (validation-based rule)
- Visual: `outputs/model_comparison/test_metrics_comparison.png`

### Slide 12 - Implementation and Dashboard
- Screenshots: Home page, Fire Detection result with Grad-CAM, Environmental Risk result, Model Performance page
- (Take them with `streamlit run app.py`; use the held-out sample images in the dropdown)
- Tech stack: Python, TensorFlow/Keras, scikit-learn, OpenCV, Streamlit

### Slide 13 - Results
- MobileNetV3Large: **98.60% test accuracy**, precision 98.98%, recall 98.22%, F1 98.60%, ROC-AUC 0.9979
- Confusion matrix: TN 780, FP 8, FN 14, TP 773 (`outputs/evaluation/confusion_matrix_test.png`)
- Cross-dataset check: see table in README (shows real-world caution)
- Sunlit-forest photo: P(fire) 0.97 → 0.49 after adding real sunlit-forest photos; fewer DSX false alarms but more missed small fires (trade-off)
- Risk model: basic weather 85.25% (Gradient Boosting), weather + FWI 98.36% (Random Forest)
- Grad-CAM examples: `outputs/gradcam/gradcam_examples.png`
- Tests: 43 / 43 automated tests passed

### Slide 14 - Limitations and Future Scope
- Limitations: single-site staged UAV fires, web images, no smoke/thermal/night data; fewer false alarms cost some missed small fires; image-level only; risk model from Algeria 2012; user-entered values
- Future: YOLO localisation, thermal + satellite (FIRMS, Sentinel-2), live weather + FWI, TFLite on drones, alerts, Indian data

### Slide 15 - Conclusion
- A working, tested, explainable two-module system
- MobileNetV3Large reached 98.60% on a leakage-free independent test set; target ≥ 90 % yes for all candidates
- Honest evaluation (validation-based selection, cross-dataset check) matters as much as the accuracy number
- Thank you / Questions
