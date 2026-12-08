# ForestGuard AI - Testing Report

{{TEST_SUMMARY}}

Command: `python -m pytest tests -v --junitxml=outputs/testing/pytest_results.xml` (raw log: `outputs/testing/pytest_output.txt`).
"Actual result" and "Status" come from the JUnit XML file written by pytest; nothing was filled in by hand.

## Test cases
{{TEST_TABLE}}

## Coverage of the requested checks
| Area | Covered by |
|---|---|
| Dataset loading, class mapping, preprocessing | test_preprocessing: counts, mapping, 224×224 RGB, RGBA/greyscale conversion |
| Missing or corrupted images | corrupted-file check in the pipeline ({{D_CORRUPT}} found) + test_no_corrupted_images_kept + non-image upload rejected |
| Split integrity and leakage | test_split_proportions, test_no_group_leakage, test_no_exact_duplicate_across_splits, test_no_image_in_two_splits |
| Model training / saving / loading | training log `logs/training.log`; test_all_candidates_saved_and_reload, test_model_and_config_saved, test_model_loads_with_expected_io |
| Fire and no-fire image prediction, confidence | test_single_image_prediction_is_valid, test_fire_and_nofire_test_images, test_prediction_is_deterministic |
| Independent test evaluation | test_reported_test_metrics_are_reproducible (re-evaluates all {{TEST_N}} test images) |
| Grad-CAM | test_gradcam_output |
| Risk: valid / invalid input, model execution, category | test_risk_assessment (12 cases incl. RH > 100, negative rain, text, missing, NaN) |
| Application start-up, navigation, upload/prediction, risk, graphs, error handling | test_app (Streamlit AppTest: all 5 pages, sample-image detection, risk form, invalid RH error) |

## Manual checks
| Check | Expected | Actual | Status |
|---|---|---|---|
| `streamlit run app.py` starts a server | HTTP 200 on http://localhost:8501 | {{MANUAL_SERVER}} | {{MANUAL_SERVER_STATUS}} |
