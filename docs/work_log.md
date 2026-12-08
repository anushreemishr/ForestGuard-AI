# Work log (what was built and executed, 6 Dec 2026)

| Phase | What was done | Commands executed | Result |
|---|---|---|---|
| 1. Environment & research | Checked Python 3.13.18, 4-core CPU, 15 GB RAM, no GPU; installed TensorFlow-CPU 2.22, Keras 3.16 etc.; compared image datasets (UAVs-FFDB from the uploaded paper, DeepFire, a 948 MB Mendeley set rejected as too large for the deadline) and environmental datasets | `pip install ...` | UAVs-FFDB + DeepFire + UCI Algerian chosen |
| 2. Data download | Downloaded raw UAVs-FFDB zips (SHA-256 verified against Mendeley), DeepFire RAR, UCI zip | `scripts/download_data.py` equivalent | 1,643 + 1,900 images, 244 records |
| 3. Preprocessing & EDA | Inventory, corruption check, MD5 + embedding near-duplicate detection, group-aware split, resize, plots | `python -m src.data_preprocessing` | 0 corrupt, 14 exact dups, 1,926 groups, 2,530/506/507 split |
| 4. CNN training | 4 architectures, 2-stage transfer learning | `python -m src.model_training --all` (log: `logs/training.log`) | 5-19 min per model on CPU |
| 5. Evaluation & selection | Validation-based selection, test report, plots, `model_config.json` | `python -m src.model_evaluation` | MobileNetV3Large selected |
| 6. Risk model | Data repair, 4 models × 2 feature sets, CV selection | `python -m src.risk_prediction --train` | Gradient Boosting / Random Forest |
| 7. Grad-CAM | Logit-based Grad-CAM (avoids saturated-sigmoid empty maps) | `python -m src.gradcam` | `outputs/gradcam/gradcam_examples.png` |
| 8. Robustness | Cross-dataset experiment | `python scripts/cross_dataset_experiment.py` (log: `logs/cross_dataset.log`) | see README §11 |
| 9. App | Streamlit dashboard, browser screenshots | `streamlit run app.py`, `scripts/take_screenshots.py` | `outputs/screenshots/` |
| 10. Tests | pytest incl. Streamlit AppTest | `python -m pytest tests -v` | see `docs/testing_report.md` |
| 11. Docs | Diagrams, notebooks (executed), README/report/PPT/viva rendered from results | `scripts/make_diagrams.py`, `scripts/build_notebooks.py` + nbconvert, `scripts/render_docs.py` | `docs/` |

Issues found and fixed during the work: home-directory path mix-up (moved data); dHash values losing leading zeros in CSV (stored as hex); union-of-pairs grouping chaining whole UAV classes into one group (switched to average-linkage clustering + flight-order chunks); off-by-one in the fine-tuning layer slice; Grad-CAM empty for very confident predictions (switched to logit gradients); doc-render key collision.
