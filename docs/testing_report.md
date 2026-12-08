# ForestGuard AI - Testing Report

**23 of 23 automated tests passed, 0 failed** (pytest, run on 2026-12-08 20:55 UTC, 91 s).

Command: `python -m pytest tests -v --junitxml=outputs/testing/pytest_results.xml` (raw log: `outputs/testing/pytest_output.txt`).
"Actual result" and "Status" come from the JUnit XML file written by pytest; nothing was filled in by hand.

## Test cases
|   # | Module             | Test case                                                         | Expected result                                                                       | Actual result   | Status   |
|----:|:-------------------|:------------------------------------------------------------------|:--------------------------------------------------------------------------------------|:----------------|:---------|
|   1 | test_app           | test_app_starts                                                   | App starts without exception; Run scan is disabled until an image is added            | As expected     | Pass     |
|   2 | test_app           | test_result_only_after_run_scan                                   | Result appears only after Run scan and clears when the image changes                  | As expected     | Pass     |
|   3 | test_prediction    | test_model_and_config_saved                                       | best model + config with class mapping, preprocessing, Grad-CAM layer                 | As expected     | Pass     |
|   4 | test_prediction    | test_model_loads_with_expected_io                                 | Model input 224x224x3, output 1 probability                                           | As expected     | Pass     |
|   5 | test_prediction    | test_all_candidates_saved_and_reload                              | Every candidate model and results file saved and reloadable                           | As expected     | Pass     |
|   6 | test_prediction    | test_single_image_prediction_is_valid[test_deepfire_fire_1.jpg]   | Label Fire/No Fire, P in [0,1], confidence >= 0.5                                     | As expected     | Pass     |
|   7 | test_prediction    | test_single_image_prediction_is_valid[test_uavsffdb_nofire_1.png] | Label Fire/No Fire, P in [0,1], confidence >= 0.5                                     | As expected     | Pass     |
|   8 | test_prediction    | test_fire_and_nofire_test_images                                  | >= 85% of test fire images -> Fire and no-fire -> No Fire                             | As expected     | Pass     |
|   9 | test_prediction    | test_reported_test_metrics_are_reproducible                       | Re-evaluated test accuracy equals the reported value                                  | As expected     | Pass     |
|  10 | test_prediction    | test_prediction_is_deterministic                                  | Same image -> same probability                                                        | As expected     | Pass     |
|  11 | test_prediction    | test_gradcam_output                                               | Heatmap in [0,1]; overlay same shape as image                                         | As expected     | Pass     |
|  12 | test_preprocessing | test_dataset_loaded_with_expected_counts                          | 11,014 images; UAVs-FFDB 1,145/498, DeepFire 950/950, DS 3,198/3,112, Commons 200/961 | As expected     | Pass     |
|  13 | test_preprocessing | test_dsx_challenge_images_not_in_training_data                    | No DSX challenge image (MD5) appears in splits.csv                                    | As expected     | Pass     |
|  14 | test_preprocessing | test_class_mapping                                                | 4 UAV classes and 2 DeepFire folders map to Fire=1 / No Fire=0                        | As expected     | Pass     |
|  15 | test_preprocessing | test_no_corrupted_images_kept                                     | No unreadable image in the split file                                                 | As expected     | Pass     |
|  16 | test_preprocessing | test_split_proportions                                            | ~70/15/15 split; both classes and sources in every split                              | As expected     | Pass     |
|  17 | test_preprocessing | test_no_group_leakage                                             | No near-duplicate group appears in two splits                                         | As expected     | Pass     |
|  18 | test_preprocessing | test_no_exact_duplicate_across_splits                             | No byte-identical file appears in two splits                                          | As expected     | Pass     |
|  19 | test_preprocessing | test_no_image_in_two_splits                                       | Every image belongs to exactly one split                                              | As expected     | Pass     |
|  20 | test_preprocessing | test_processed_images_exist_and_are_224_rgb                       | Processed images are 224x224 RGB                                                      | As expected     | Pass     |
|  21 | test_preprocessing | test_load_rgb_converts_rgba_and_grayscale                         | RGBA / L / P images become 224x224x3 uint8                                            | As expected     | Pass     |
|  22 | test_preprocessing | test_load_image_from_bytes_and_rejects_non_image                  | Bytes load; non-image input raises ValueError                                         | As expected     | Pass     |
|  23 | test_preprocessing | test_dhash_is_resize_robust                                       | Perceptual hash nearly unchanged after resizing                                       | As expected     | Pass     |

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
| Application start-up and scan flow | test_app (Streamlit AppTest: page starts, no result before *Run scan*, result after it, cleared when the image changes) |

## Manual checks
| Check | Expected | Actual | Status |
|---|---|---|---|
| `streamlit run app.py` starts a server | HTTP 200 on http://localhost:8501 | HTTP 200 from http://localhost:8501 (streamlit 1.55, headless) | Pass |
