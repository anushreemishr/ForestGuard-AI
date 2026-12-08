# ForestGuard AI - Presentation Outline (15 slides)

Speaking time ≈ 12-15 minutes (about 1 minute per slide). Images referenced are in the project folder.

---

### Slide 1 - Title
- **ForestGuard AI: Intelligent Forest Fire Detection System Using Deep Learning**
- Name, roll number, guide, department, institute, year
- Visual: app screenshot (`outputs/screenshots/01_home.png`) or `assets/samples/test_deepfire_fire_1.jpg`

### Slide 2 - Introduction
- Forests: biodiversity, carbon storage, livelihoods
- Wildfires are growing in frequency and intensity; early detection limits damage
- AI can watch camera/drone images 24×7 and flag visible fire
- Say: "Our system answers one question clearly - is there fire in this image, and what made the model think so?"

### Slide 3 - Problem Statement
- Manual detection is slow and has limited coverage
- Many AI demos report inflated accuracy because near-identical video frames leak into the test set
- Goal: an accurate, honestly evaluated, explainable detection system that runs on a normal laptop

### Slide 4 - Objectives
1. Compare pretrained CNNs for Fire / No Fire
2. Leakage-safe split and independent test evaluation; target ≥ 90 %
3. Grad-CAM explanations
4. Streamlit web app + automated tests

### Slide 5 - Literature Review
- Aarich et al. 2024 - review of deep learning for fire detection/prediction from satellite images
- Mowla et al. 2024 - UAVs-FFDB drone dataset (used here)
- Architectures: ResNet (2016), DenseNet (2017), MobileNetV3 (2019), EfficientNet (2019); Grad-CAM (2017)
- Gap: frame-level leakage, single-dataset testing, no explanations

### Slide 6 - Existing System
- Watch-towers/patrols; point sensors; satellite hotspots (hours of delay, coarse pixels); colour-rule video systems (false alarms)
- Table: approach vs limitation (from report Section 5)

### Slide 7 - Proposed System
- Module A: CNN fire detection with confidence
- Module B: Grad-CAM explanation
- Module C: Streamlit web app (single and batch scan)
- Key idea: honest evaluation

### Slide 8 - System Architecture
- Visual: `docs/architecture.png`
- Walk through the pipeline from upload to result

### Slide 9 - Dataset Description
- UAVs-FFDB: 1,643 drone images, 4 classes → Fire 1,145 / No Fire 498 (Mendeley, CC BY 4.0)
- DeepFire: 1,900 forest images, 950 / 950 (Mendeley, CC BY 4.0)
- Fire look-alikes: DS hard negatives + hard-negative mining (Zenodo, CC BY 4.0); {{COMMONS_NOFIRE}} sunlight-through-trees + {{COMMONS_FIRE}} wildfire photos (Wikimedia Commons)
- DSX: 500 hard images, test only
- Total {{D_TOTAL}} images · {{D_CORRUPT}} corrupt · {{D_DUP}} exact duplicates
- Visual: `outputs/dataset_analysis/sample_images.png`, `class_distribution.png`

### Slide 10 - Methodology
- Leakage control: near-duplicate grouping → {{D_GROUPS}} groups → group split {{D_TRAIN}} / {{D_VAL}} / {{D_TEST}}
- Transfer learning: frozen backbone → fine-tune top layers; augmentation on training batches only; class weights; EarlyStopping
- Model selection on VALIDATION; test used once
- Visual: `docs/workflow.png`, `docs/model_architecture.png`

### Slide 11 - Model Comparison
{{IMG_TABLE_SHORT}}

- Selected: **{{BEST}}** (validation-based rule)
- Visual: `outputs/model_comparison/test_metrics_comparison.png`

### Slide 12 - Implementation and Web App
- Screenshots in `outputs/screenshots/`: the scanner, a fire result and a no-fire result
- Live demo: `streamlit run app.py`, use the Samples tab or a batch scan
- Tech stack: Python, TensorFlow/Keras, scikit-learn, OpenCV, Streamlit

### Slide 13 - Results
- {{BEST}}: **{{BEST_TEST_ACC}} test accuracy**, precision {{BEST_PREC}}, recall {{BEST_REC}}, F1 {{BEST_F1}}, ROC-AUC {{BEST_AUC}}
- Confusion matrix: TN {{TN}}, FP {{FP}}, FN {{FN}}, TP {{TP}} (`outputs/evaluation/confusion_matrix_test.png`)
- Cross-dataset check: see table in README (shows real-world caution)
- Sunlit-forest photo: P(fire) {{SUN_P_BASE}} → {{SUN_P_FINAL}} after adding real sunlit-forest photos; fewer DSX false alarms but more missed small fires (trade-off)
- Grad-CAM examples: `outputs/gradcam/gradcam_examples.png`
- Tests: {{TEST_PASSED}} / {{TESTS_N}} automated tests passed

### Slide 14 - Limitations and Future Scope
- Limitations: single-site staged UAV fires, web images, no smoke/thermal/night data; fewer false alarms cost some missed small fires; image-level only; no live camera feed
- Future: YOLO localisation, thermal + satellite (FIRMS, Sentinel-2), TFLite on drones, alerts, Indian data

### Slide 15 - Conclusion
- A working, tested, explainable fire detection system
- {{BEST}} reached {{BEST_TEST_ACC}} on a leakage-free independent test set; target ≥ 90 % {{ALL_ABOVE_90}} for all candidates
- Honest evaluation (validation-based selection, cross-dataset check) matters as much as the accuracy number
- Thank you / Questions
