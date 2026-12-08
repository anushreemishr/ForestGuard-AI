# ForestGuard AI - Testing Report

**43 of 43 automated tests passed, 0 failed** (pytest, run on 2026-12-08 10:38 UTC, 160 s).

Command: `python -m pytest tests -v --junitxml=outputs/testing/pytest_results.xml` (raw log: `outputs/testing/pytest_output.txt`).
"Actual result" and "Status" come from the JUnit XML file written by pytest; nothing was filled in by hand.

## Test cases
|   # | Module               | Test case                                                         | Expected result                                                                       | Actual result   | Status   |
|----:|:---------------------|:------------------------------------------------------------------|:--------------------------------------------------------------------------------------|:----------------|:---------|
|   1 | test_app             | test_app_starts                                                   | App starts without exception and shows the title                                      | As expected     | Pass     |
|   2 | test_app             | test_navigation[🏠 Home]                                          | Each of the 5 pages renders without exception                                         | As expected     | Pass     |
|   3 | test_app             | test_navigation[🔥 Fire Detection]                                | Each of the 5 pages renders without exception                                         | As expected     | Pass     |
|   4 | test_app             | test_navigation[🌡️ Environmental Risk]                             | Each of the 5 pages renders without exception                                         | As expected     | Pass     |
|   5 | test_app             | test_navigation[📊 Model Performance]                             | Each of the 5 pages renders without exception                                         | As expected     | Pass     |
|   6 | test_app             | test_navigation[ℹ️ About the Project]                              | Each of the 5 pages renders without exception                                         | As expected     | Pass     |
|   7 | test_app             | test_detection_with_sample_image                                  | Selecting a sample + Detect Fire shows result with confidence                         | As expected     | Pass     |
|   8 | test_app             | test_risk_assessment_flow                                         | Assess Risk shows a risk category and probability                                     | As expected     | Pass     |
|   9 | test_app             | test_risk_invalid_input_shows_error                               | RH = 150 shows an 'Invalid input' error, app keeps running                            | As expected     | Pass     |
|  10 | test_prediction      | test_model_and_config_saved                                       | best model + config with class mapping, preprocessing, Grad-CAM layer                 | As expected     | Pass     |
|  11 | test_prediction      | test_model_loads_with_expected_io                                 | Model input 224x224x3, output 1 probability                                           | As expected     | Pass     |
|  12 | test_prediction      | test_all_candidates_saved_and_reload                              | Every candidate model and results file saved and reloadable                           | As expected     | Pass     |
|  13 | test_prediction      | test_single_image_prediction_is_valid[test_deepfire_fire_1.jpg]   | Label Fire/No Fire, P in [0,1], confidence >= 0.5                                     | As expected     | Pass     |
|  14 | test_prediction      | test_single_image_prediction_is_valid[test_uavsffdb_nofire_1.png] | Label Fire/No Fire, P in [0,1], confidence >= 0.5                                     | As expected     | Pass     |
|  15 | test_prediction      | test_fire_and_nofire_test_images                                  | >= 85% of test fire images -> Fire and no-fire -> No Fire                             | As expected     | Pass     |
|  16 | test_prediction      | test_reported_test_metrics_are_reproducible                       | Re-evaluated test accuracy equals the reported value                                  | As expected     | Pass     |
|  17 | test_prediction      | test_prediction_is_deterministic                                  | Same image -> same probability                                                        | As expected     | Pass     |
|  18 | test_prediction      | test_gradcam_output                                               | Heatmap in [0,1]; overlay same shape as image                                         | As expected     | Pass     |
|  19 | test_preprocessing   | test_dataset_loaded_with_expected_counts                          | 11,014 images; UAVs-FFDB 1,145/498, DeepFire 950/950, DS 3,198/3,112, Commons 200/961 | As expected     | Pass     |
|  20 | test_preprocessing   | test_dsx_challenge_images_not_in_training_data                    | No DSX challenge image (MD5) appears in splits.csv                                    | As expected     | Pass     |
|  21 | test_preprocessing   | test_class_mapping                                                | 4 UAV classes and 2 DeepFire folders map to Fire=1 / No Fire=0                        | As expected     | Pass     |
|  22 | test_preprocessing   | test_no_corrupted_images_kept                                     | No unreadable image in the split file                                                 | As expected     | Pass     |
|  23 | test_preprocessing   | test_split_proportions                                            | ~70/15/15 split; both classes and sources in every split                              | As expected     | Pass     |
|  24 | test_preprocessing   | test_no_group_leakage                                             | No near-duplicate group appears in two splits                                         | As expected     | Pass     |
|  25 | test_preprocessing   | test_no_exact_duplicate_across_splits                             | No byte-identical file appears in two splits                                          | As expected     | Pass     |
|  26 | test_preprocessing   | test_no_image_in_two_splits                                       | Every image belongs to exactly one split                                              | As expected     | Pass     |
|  27 | test_preprocessing   | test_processed_images_exist_and_are_224_rgb                       | Processed images are 224x224 RGB                                                      | As expected     | Pass     |
|  28 | test_preprocessing   | test_load_rgb_converts_rgba_and_grayscale                         | RGBA / L / P images become 224x224x3 uint8                                            | As expected     | Pass     |
|  29 | test_preprocessing   | test_load_image_from_bytes_and_rejects_non_image                  | Bytes load; non-image input raises ValueError                                         | As expected     | Pass     |
|  30 | test_preprocessing   | test_dhash_is_resize_robust                                       | Perceptual hash nearly unchanged after resizing                                       | As expected     | Pass     |
|  31 | test_risk_assessment | test_dataset_cleaning                                             | 244 rows, 138 fire, malformed row repaired (DC=14.6, ISI=9)                           | As expected     | Pass     |
|  32 | test_risk_assessment | test_model_bundle_loads                                           | Risk model bundle has both feature sets                                               | As expected     | Pass     |
|  33 | test_risk_assessment | test_valid_input_returns_category[weather]                        | Probability in [0,1] and category Low/Moderate/High                                   | As expected     | Pass     |
|  34 | test_risk_assessment | test_valid_input_returns_category[weather_fwi]                    | Probability in [0,1] and category Low/Moderate/High                                   | As expected     | Pass     |
|  35 | test_risk_assessment | test_dangerous_vs_safe_conditions                                 | Hot-dry-windy scores higher than cool-wet; wet = Low                                  | As expected     | Pass     |
|  36 | test_risk_assessment | test_invalid_input_rejected[bad0]                                 | RH>100, negative rain, text, missing, NaN -> ValueError                               | As expected     | Pass     |
|  37 | test_risk_assessment | test_invalid_input_rejected[bad1]                                 | RH>100, negative rain, text, missing, NaN -> ValueError                               | As expected     | Pass     |
|  38 | test_risk_assessment | test_invalid_input_rejected[bad2]                                 | RH>100, negative rain, text, missing, NaN -> ValueError                               | As expected     | Pass     |
|  39 | test_risk_assessment | test_invalid_input_rejected[bad3]                                 | RH>100, negative rain, text, missing, NaN -> ValueError                               | As expected     | Pass     |
|  40 | test_risk_assessment | test_invalid_input_rejected[bad4]                                 | RH>100, negative rain, text, missing, NaN -> ValueError                               | As expected     | Pass     |
|  41 | test_risk_assessment | test_out_of_training_range_warns                                  | Extrapolation warning for out-of-range temperature                                    | As expected     | Pass     |
|  42 | test_risk_assessment | test_unknown_feature_set                                          | Unknown feature set -> ValueError                                                     | As expected     | Pass     |
|  43 | test_risk_assessment | test_risk_category_bins                                           | 0.1->Low, 0.5->Moderate, 0.9->High                                                    | As expected     | Pass     |

## Coverage of the requested checks
| Area | Covered by |
|---|---|
| Dataset loading, class mapping, preprocessing | test_preprocessing: counts, mapping, 224×224 RGB, RGBA/greyscale conversion |
| Missing or corrupted images | corrupted-file check in the pipeline (0 found) + test_no_corrupted_images_kept + non-image upload rejected |
| Split integrity and leakage | test_split_proportions, test_no_group_leakage, test_no_exact_duplicate_across_splits, test_no_image_in_two_splits |
| Model training / saving / loading | training log `logs/training.log`; test_all_candidates_saved_and_reload, test_model_and_config_saved, test_model_loads_with_expected_io |
| Fire and no-fire image prediction, confidence | test_single_image_prediction_is_valid, test_fire_and_nofire_test_images, test_prediction_is_deterministic |
| Independent test evaluation | test_reported_test_metrics_are_reproducible (re-evaluates all 1575 test images) |
| Grad-CAM | test_gradcam_output |
| Risk: valid / invalid input, model execution, category | test_risk_assessment (12 cases incl. RH > 100, negative rain, text, missing, NaN) |
| Application start-up, navigation, upload/prediction, risk, graphs, error handling | test_app (Streamlit AppTest: all 5 pages, sample-image detection, risk form, invalid RH error) |

## Manual checks
| Check | Expected | Actual | Status |
|---|---|---|---|
| `streamlit run app.py` starts a server | HTTP 200 on http://localhost:8501 | HTTP 200 from http://localhost:8501 (streamlit 1.68, headless) | Pass |
