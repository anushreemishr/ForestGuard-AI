### Problem statement
Forest fires destroy biodiversity, release large amounts of carbon and threaten nearby settlements. Manual watch-towers and patrols are slow and cover only part of a forest. ForestGuard AI answers one monitoring question, **"Is there a fire in this image?"**, with an honestly evaluated model.

### Objectives
1. Build a deep-learning classifier that labels a forest image as **Fire** or **No Fire** with a confidence score.
2. Compare several pretrained CNN architectures on the same leakage-safe split and select the best one using validation data only.
3. Reach ≥ 90 % accuracy on an independent test set if the data supports it, and report the real number either way.
4. Explain the image decisions with Grad-CAM.
5. Offer it as an easy-to-use Streamlit web app.

### Existing system
- Human lookouts, ground patrols and phone reports: slow, subjective, limited coverage at night.
- Classical sensor systems (smoke / temperature sensors) need dense deployment and suffer false alarms.
- Satellite hotspot products (e.g. MODIS/VIIRS) have revisit times of hours and coarse resolution.
- Many student/academic CNN demos report very high accuracy on random splits of video frames, where almost identical frames sit in both training and test sets, which inflates accuracy.

### Proposed system
- **Module A** - transfer-learning CNN chosen from 3 architectures (ResNet50 did not fit in the 4 GB training GPU), trained on drone images, varied forest photos and fire look-alikes (sunsets, glowing clouds, lights, sunlight through trees) labelled No Fire.
- **Module B** - Grad-CAM heatmaps for single-image predictions.
- **Module C** - Streamlit web app with single-image and batch scan.
- **Leakage control** - near-duplicate images are grouped and each group is kept within one split.

### Methodology
1. Collect datasets (UAVs-FFDB, DeepFire) from Mendeley Data; add fire look-alikes from DS (Zenodo) and Wikimedia Commons; keep DSX (Zenodo) as a test-only challenge set.
2. Inventory, corruption check, exact (MD5) and near-duplicate (embedding clustering + flight-order chunks) detection.
3. Group-aware stratified 70 / 15 / 15 split, then resize to 224 × 224 RGB.
4. Train each CNN in two stages: frozen backbone + new head, then fine-tune the top layers (EarlyStopping, ModelCheckpoint, class weights, label-preserving augmentation including a synthetic sun glare on training batches only).
5. Select the model on validation fire-F1 / fire-recall; evaluate it once on the test set.
6. Build Grad-CAM and the Streamlit app; test everything with pytest.

### Technologies used
Python 3.13 · TensorFlow 2.22 / Keras 3 · scikit-learn · Pandas · NumPy · OpenCV · Pillow · Matplotlib · Streamlit · pytest

### Datasets
| Dataset | Source | Licence | Size | Used for |
|---|---|---|---|---|
| UAVs-FFDB (Mowla et al., 2024) | Mendeley Data, doi:10.17632/5m98kvdkyt | CC BY 4.0 | 1,643 raw drone images, 4 classes → Fire 1,145 / No Fire 498 | Image classifier |
| DeepFire "Dataset for Forest Fire Detection" (Khan et al., 2022) | Mendeley Data, doi:10.17632/gjmr63rz2r.1 | CC BY 4.0 | 1,900 images (950 fire / 950 no fire), 250 × 250 | Image classifier |
| DS (Zhong et al., 2026) | Zenodo, doi:10.5281/zenodo.24358401 | CC BY 4.0 | subset: hard negatives by name + mined from the model's errors, with matching fire images | Image classifier |
| DSX (Zhong et al., 2026) | Zenodo, doi:10.5281/zenodo.24358401 | CC BY 4.0 | 500 hard images (250 / 250) | Challenge test only |
| Wikimedia Commons | commons.wikimedia.org (credits in `docs/commons_attribution.md`) | CC0 / PD / CC BY / CC BY-SA | sunlight-through-trees and wildfire photos | Image classifier |

### Limitations
- UAVs-FFDB was recorded at one site in Turkey with controlled stick-pile fires; some "fire incident" frames show unlit piles. DeepFire images come from web searches. Fire look-alikes were added as No Fire training images, but some sunsets, lights and small or faint fires are still misclassified; fewer false alarms came with more missed small fires (see the DSX results).
- The image model classifies a whole image; it does not localise fire, estimate its size, or predict spread.
- Grad-CAM shows where the model looked, not whether it is right.

### Future scope
- Add smoke detection and object detection / segmentation (e.g. YOLO) to localise fire.
- Train on larger, more diverse wildfire data and on thermal / infrared imagery.
- Integrate satellite hotspot data (MODIS / VIIRS) as an extra alert source.
- Deploy a quantised MobileNet model on drones / edge devices with an alerting service.
- Train and calibrate with local imagery from Indian forest departments.
