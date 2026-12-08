"""Fill the documentation templates (docs/templates/*.md) with the ACTUAL experiment results.

Every number in README.md / project_report.md / ppt_outline.md / viva_questions.md /
testing_report.md comes from the JSON/CSV files written by the code, so nothing is typed
by hand.

Run:  python scripts/render_docs.py
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs"
TPL = ROOT / "docs" / "templates"


def pct(x):
    return f"{100 * x:.2f}%"


def load(p):
    p = ROOT / p
    return json.load(open(p)) if p.exists() else None


def img_table():
    df = pd.read_csv(OUT / "model_comparison" / "model_comparison.csv")
    cols = ["Model", "Val Acc", "Val F1 (Fire)", "Test Acc", "Test Precision (Fire)", "Test Recall (Fire)",
            "Test F1 (Fire)", "Test ROC-AUC", "Missed fires (test)", "False alarms (test)", "Params (M)",
            "Model size (MB)", "Train time (min)", "Inference (ms/img, CPU)"]
    d = df[cols].copy()
    for c in ["Val Acc", "Val F1 (Fire)", "Test Acc", "Test Precision (Fire)", "Test Recall (Fire)", "Test F1 (Fire)"]:
        d[c] = d[c].map(pct)
    d["Test ROC-AUC"] = d["Test ROC-AUC"].map(lambda v: f"{v:.4f}")
    for c in ["Params (M)", "Model size (MB)", "Train time (min)", "Inference (ms/img, CPU)"]:
        d[c] = d[c].map(lambda v: f"{v:.1f}")
    return d.to_markdown(index=False)


def short_img_table():
    df = pd.read_csv(OUT / "model_comparison" / "model_comparison.csv")
    d = df[["Model", "Test Acc", "Test Precision (Fire)", "Test Recall (Fire)", "Test F1 (Fire)", "Inference (ms/img, CPU)", "Model size (MB)"]].copy()
    for c in ["Test Acc", "Test Precision (Fire)", "Test Recall (Fire)", "Test F1 (Fire)"]:
        d[c] = d[c].map(pct)
    d["Inference (ms/img, CPU)"] = d["Inference (ms/img, CPU)"].map(lambda v: f"{v:.0f}")
    d["Model size (MB)"] = d["Model size (MB)"].map(lambda v: f"{v:.0f}")
    return d.to_markdown(index=False)


def risk_table(res, fs):
    rows = []
    r = res["feature_sets"][fs]
    for n, v in r["models"].items():
        rows.append({"Model": n + (" ✅ selected" if n == r["selected"] else ""),
                     "5-fold CV accuracy (train)": f"{v['cv_accuracy_mean']:.4f} ± {v['cv_accuracy_std']:.4f}",
                     "5-fold CV F1": f"{v['cv_f1_mean']:.4f}", "Test accuracy": pct(v["test"]["accuracy"]),
                     "Test precision": pct(v["test"]["precision_fire"]), "Test recall": pct(v["test"]["recall_fire"]),
                     "Test F1": pct(v["test"]["f1_fire"])})
    return pd.DataFrame(rows).to_markdown(index=False)


def tests_info():
    xml = OUT / "testing" / "pytest_results.xml"
    if not xml.exists():
        return {"TEST_SUMMARY": "_Tests not run yet._", "TEST_TABLE": ""}
    root = ET.parse(xml).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    rows = []
    for tc in suite.iter("testcase"):
        failed = tc.find("failure") is not None or tc.find("error") is not None
        skipped = tc.find("skipped") is not None
        doc = DESCRIPTIONS.get(re.sub(r"\[.*\]$", "", tc.get("name")), ("", ""))
        rows.append({"#": len(rows) + 1, "Module": tc.get("classname").split(".")[-1],
                     "Test case": re.sub(r"\\U([0-9a-fA-F]{8})|\\u([0-9a-fA-F]{4})", lambda mm: chr(int(mm.group(1) or mm.group(2), 16)), tc.get("name")), "Expected result": doc[0],
                     "Actual result": "As expected" if not (failed or skipped) else ("Skipped" if skipped else "Did not match - see log"),
                     "Status": "Fail" if failed else ("Skip" if skipped else "Pass")})
    t = pd.DataFrame(rows)
    n, f = len(t), int((t.Status == "Fail").sum())
    summary = (f"**{n - f} of {n} automated tests passed, {f} failed** "
               f"(pytest, run on {suite.get('timestamp', '')[:16].replace('T', ' ')} UTC, {float(suite.get('time')):.0f} s).")
    return {"TEST_SUMMARY": summary, "TEST_TABLE": t.to_markdown(index=False), "TESTS_N": str(n), "TEST_PASSED": str(n - f)}


DESCRIPTIONS = {
    "test_dataset_loaded_with_expected_counts": ("11,014 images; UAVs-FFDB 1,145/498, DeepFire 950/950, DS 3,198/3,112, Commons 200/961",),
    "test_dsx_challenge_images_not_in_training_data": ("No DSX challenge image (MD5) appears in splits.csv",),
    "test_class_mapping": ("4 UAV classes and 2 DeepFire folders map to Fire=1 / No Fire=0",),
    "test_no_corrupted_images_kept": ("No unreadable image in the split file",),
    "test_split_proportions": ("~70/15/15 split; both classes and sources in every split",),
    "test_no_group_leakage": ("No near-duplicate group appears in two splits",),
    "test_no_exact_duplicate_across_splits": ("No byte-identical file appears in two splits",),
    "test_no_image_in_two_splits": ("Every image belongs to exactly one split",),
    "test_processed_images_exist_and_are_224_rgb": ("Processed images are 224x224 RGB",),
    "test_load_rgb_converts_rgba_and_grayscale": ("RGBA / L / P images become 224x224x3 uint8",),
    "test_load_image_from_bytes_and_rejects_non_image": ("Bytes load; non-image input raises ValueError",),
    "test_dhash_is_resize_robust": ("Perceptual hash nearly unchanged after resizing",),
    "test_dataset_cleaning": ("244 rows, 138 fire, malformed row repaired (DC=14.6, ISI=9)",),
    "test_model_bundle_loads": ("Risk model bundle has both feature sets",),
    "test_valid_input_returns_category": ("Probability in [0,1] and category Low/Moderate/High",),
    "test_dangerous_vs_safe_conditions": ("Hot-dry-windy scores higher than cool-wet; wet = Low",),
    "test_invalid_input_rejected": ("RH>100, negative rain, text, missing, NaN -> ValueError",),
    "test_out_of_training_range_warns": ("Extrapolation warning for out-of-range temperature",),
    "test_unknown_feature_set": ("Unknown feature set -> ValueError",),
    "test_risk_category_bins": ("0.1->Low, 0.5->Moderate, 0.9->High",),
    "test_model_and_config_saved": ("best model + config with class mapping, preprocessing, Grad-CAM layer",),
    "test_model_loads_with_expected_io": ("Model input 224x224x3, output 1 probability",),
    "test_all_candidates_saved_and_reload": ("Every candidate model and results file saved and reloadable",),
    "test_single_image_prediction_is_valid": ("Label Fire/No Fire, P in [0,1], confidence >= 0.5",),
    "test_fire_and_nofire_test_images": (">= 85% of test fire images -> Fire and no-fire -> No Fire",),
    "test_reported_test_metrics_are_reproducible": ("Re-evaluated test accuracy equals the reported value",),
    "test_prediction_is_deterministic": ("Same image -> same probability",),
    "test_gradcam_output": ("Heatmap in [0,1]; overlay same shape as image",),
    "test_app_starts": ("App starts without exception and shows the title",),
    "test_navigation": ("Each of the 5 pages renders without exception",),
    "test_detection_with_sample_image": ("Selecting a sample + Detect Fire shows result with confidence",),
    "test_risk_assessment_flow": ("Assess Risk shows a risk category and probability",),
    "test_risk_invalid_input_shows_error": ("RH = 150 shows an 'Invalid input' error, app keeps running",),
}


def main():
    cfg = load("models/model_config.json")
    res = load("outputs/environmental/risk_model_results.json")
    data = load("outputs/dataset_analysis/dataset_summary.json")
    best = load("outputs/evaluation/best_model_results.json")
    cross = load("outputs/evaluation/cross_dataset_results.json")
    cmp = pd.read_csv(OUT / "model_comparison" / "model_comparison.csv")
    m, v = cfg["test_metrics"], cfg["val_metrics"]
    cm = m["confusion_matrix"]
    rw, rf = res["feature_sets"]["weather"], res["feature_sets"]["weather_fwi"]
    rwt, rft = rw["models"][rw["selected"]]["test"], rf["models"][rf["selected"]]["test"]
    k = {
        "BEST": cfg["architecture"], "BEST_TEST_ACC": pct(m["accuracy"]), "BEST_PREC": pct(m["precision_fire"]),
        "BEST_REC": pct(m["recall_fire"]), "BEST_F1": pct(m["f1_fire"]), "BEST_MACRO_F1": pct(m["f1_macro"]),
        "BEST_AUC": f"{m['roc_auc']:.4f}", "BEST_VAL_ACC": pct(v["accuracy"]), "BEST_VAL_F1": pct(v["f1_fire"]),
        "BEST_VAL_REC": pct(v["recall_fire"]),
        "TN": str(cm[0][0]), "FP": str(cm[0][1]), "FN": str(cm[1][0]), "TP": str(cm[1][1]), "TEST_N": str(m["n"]),
        "BEST_PARAMS": f"{cfg['params'] / 1e6:.2f} M", "BEST_SIZE": f"{cfg['model_size_mb']:.1f} MB",
        "BEST_MS": f"{cfg['inference_ms_per_image']:.0f} ms", "BEST_LAYER": cfg["gradcam_layer"],
        "BEST_EPOCHS": f"{best['stage1_epochs']} + {best['stage2_epochs']}",
        "IMG_TABLE": img_table(), "IMG_TABLE_SHORT": short_img_table(),
        "N_MODELS": str(len(cmp)), "MODELS_LIST": ", ".join(cmp.Model),
        "MIN_TEST_ACC": pct(cmp["Test Acc"].min()), "MAX_TEST_ACC": pct(cmp["Test Acc"].max()),
        "ALL_ABOVE_90": "yes" if cmp["Test Acc"].min() >= 0.9 else "no",
        "PER_SOURCE": pd.DataFrame([{"Test subset": s, "Images": x["n"], "Accuracy": pct(x["accuracy"]),
                                     "Fire recall": pct(x["recall_fire"]), "Fire precision": pct(x["precision_fire"]),
                                     "Confusion matrix [[TN,FP],[FN,TP]]": str(x["confusion_matrix"])}
                                    for s, x in best["test_by_source"].items()]).to_markdown(index=False),
        "RISK_TABLE_W": risk_table(res, "weather"), "RISK_TABLE_F": risk_table(res, "weather_fwi"),
        "RISK_SEL_W": rw["selected"], "RISK_SEL_F": rf["selected"],
        "RISK_ACC_W": pct(rwt["accuracy"]), "RISK_F1_W": pct(rwt["f1_fire"]), "RISK_REC_W": pct(rwt["recall_fire"]),
        "RISK_ACC_F": pct(rft["accuracy"]), "RISK_F1_F": pct(rft["f1_fire"]), "RISK_REC_F": pct(rft["recall_fire"]),
        "RISK_CM_W": str(rwt["confusion_matrix"]), "RISK_CM_F": str(rft["confusion_matrix"]),
        "RISK_TOP_W": ", ".join(f"{a} ({b:.2f})" for a, b in sorted(rw["importances"].items(), key=lambda t: -t[1])[:3]),
        "RISK_TOP_F": ", ".join(f"{a} ({b:.2f})" for a, b in sorted(rf["importances"].items(), key=lambda t: -t[1])[:3]),
        "D_TOTAL": f"{data['total_images']:,}", "D_FIRE": f"{data['fire']:,}", "D_NOFIRE": f"{data['no_fire']:,}",
        "D_GROUPS": f"{data['n_groups']:,}", "D_DUP": str(data["exact_duplicates"]), "D_CORRUPT": str(data["corrupted_images"]),
        "D_NEARDUP": f"{data['near_duplicate_pairs_cos_ge_0_95']:,}", "D_LARGEST": str(data["largest_group"]),
        "D_TRAIN": f"{sum(data['by_split']['train'].values()):,}", "D_VAL": f"{sum(data['by_split']['val'].values()):,}",
        "D_TEST": f"{sum(data['by_split']['test'].values()):,}",
        "D_SPLIT_TABLE": pd.DataFrame([{"Split": s, "Fire": data["by_split"][s]["fire"], "No Fire": data["by_split"][s]["no_fire"],
                                        "Total": data["by_split"][s]["fire"] + data["by_split"][s]["no_fire"]}
                                       for s in ["train", "val", "test"]]).to_markdown(index=False),
    }
    if cross:
        rows = []
        for r in cross["results"]:
            rows.append({"Trained on": r["train_on"], f"Same-dataset test acc": pct(r["same_dataset_test"]["accuracy"]),
                         "Tested on (unseen dataset)": r["test_on"], "Accuracy": pct(r["other_dataset_all_images"]["accuracy"]),
                         "Fire recall": pct(r["other_dataset_all_images"]["recall_fire"]),
                         "No-Fire recall (specificity)": pct(r["other_dataset_all_images"]["confusion_matrix"][0][0] /
                                                            max(1, sum(r["other_dataset_all_images"]["confusion_matrix"][0])))})
        k["CROSS_TABLE"] = pd.DataFrame(rows).to_markdown(index=False)
    else:
        k["CROSS_TABLE"] = "_Cross-dataset experiment not run._"
    # hard-negative challenge test (DSX): baseline models vs final models
    dsx_rows = []
    for arch in ["MobileNetV3Large", "EfficientNetB0", "ResNet50", "DenseNet121"]:
        before = load(f"outputs/evaluation/dsx_challenge_baseline{'' if arch == 'MobileNetV3Large' else '_' + arch}.json")
        after = load(f"outputs/evaluation/dsx_challenge_commons_{arch}.json")
        if not before or not after:
            continue
        b, a = before["metrics"], after["metrics"]
        dsx_rows.append({"Model": arch, "DSX accuracy before": pct(b["accuracy"]), "DSX accuracy after": pct(a["accuracy"]),
                         "False alarms before (of 250)": b["confusion_matrix"][0][1],
                         "False alarms after (of 250)": a["confusion_matrix"][0][1],
                         "Missed fires before (of 250)": b["confusion_matrix"][1][0],
                         "Missed fires after (of 250)": a["confusion_matrix"][1][0]})
    k["DSX_TABLE"] = pd.DataFrame(dsx_rows).to_markdown(index=False) if dsx_rows else "_DSX challenge test not run._"
    ds = load("outputs/dataset_analysis/ds_addition.json") or {}
    k["DS_ADDED"] = f"{ds.get('added', 0):,}"
    k["DS_REMOVED_DSX"] = str(ds.get("removed_overlap_with_DSX", 0))
    k["DS_HARD"] = f"{ds.get('picked_fire_like_nofire', 0):,}"
    mi = load("outputs/dataset_analysis/ds_mining.json") or {}
    k["MINED_SCORED"] = f"{mi.get('unused_nofire_scored', 0):,}"
    k["MINED_CALLED"] = f"{mi.get('mined_nofire_called_fire_at_0.5', 0):,}"
    k["MINED_ADDED"] = f"{mi.get('added', 0):,}"
    co = load("outputs/dataset_analysis/commons_addition.json") or {}
    sp = pd.read_csv(ROOT / "data" / "processed" / "splits.csv")
    k["COMMONS_ADDED"] = f"{co.get('added', 0):,}"
    k["COMMONS_NOFIRE"] = f"{int(((sp.source == 'Commons') & (sp.label == 0)).sum()):,}"
    k["COMMONS_FIRE"] = f"{int(((sp.source == 'Commons') & (sp.label == 1)).sum()):,}"
    k["COMMONS_DROPPED"] = str(co.get("fire_photos_dropped_no_visible_fire", 0))
    k["COMMONS_EASY"] = str(co.get("nofire_photos_called_fire_by_current_model", 0))
    hist = load("outputs/evaluation/sunlight_fix_history.json") or {}
    k["SUN_TABLE"] = pd.DataFrame([{"Step": f"{i + 1}. {v['description']}",
                                    "Sunlit-forest photo P(fire)": f"{v['user_photo_p_fire']:.2f} ({v['user_photo_label']})",
                                    "DSX accuracy": pct(v["dsx_accuracy"]),
                                    "DSX false alarms (of 250)": v["dsx_false_alarms"],
                                    "DSX missed fires (of 250)": v["dsx_missed_fires"]}
                                   for i, v in enumerate(hist.values())]).to_markdown(index=False) if hist else "_not run_"
    k["SUN_P_BASE"] = f"{list(hist.values())[0]['user_photo_p_fire']:.2f}" if hist else "-"
    k["SUN_P_FINAL"] = f"{list(hist.values())[-1]['user_photo_p_fire']:.2f}" if hist else "-"
    # attribution list for the Wikimedia Commons photos (CC BY / CC BY-SA require it)
    prov = ROOT / "data" / "processed" / "commons_provenance.csv"
    if prov.exists():
        pv = pd.read_csv(prov)
        lines = ["# Wikimedia Commons image credits", "",
                 f"{len(pv):,} photos from Wikimedia Commons are part of the ForestGuard AI image dataset "
                 "(downloaded as 500 px thumbnails by `scripts/add_commons_sunlight.py`, resized to 224x224, "
                 "used unmodified otherwise). Each line: file, author, license, source page.", ""]
        for r in pv.itertuples():
            author = str(r.artist).replace("\n", " ").strip() if isinstance(r.artist, str) and r.artist.strip() else "unknown"
            lines.append(f"- {r.title.removeprefix('File:')} - {author} - {r.license} - {r.page}")
        (ROOT / "docs" / "commons_attribution.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    k.update(tests_info())
    man = load("outputs/testing/manual_checks.json") or {}
    k["MANUAL_SERVER"] = man.get("server", "not run")
    k["MANUAL_SERVER_STATUS"] = man.get("server_status", "-")
    acc_min, acc_max = cmp["Test Acc"].min(), cmp["Test Acc"].max()
    if m["accuracy"] >= 0.9:
        k["TARGET_SENTENCE"] = (f"met - the selected model reached {k['BEST_TEST_ACC']} on the independent test set. "
                                f"Test accuracy of all {k['N_MODELS']} candidates ranged from {k['MIN_TEST_ACC']} to {k['MAX_TEST_ACC']}.")
    else:
        k["TARGET_SENTENCE"] = (f"not met - the selected model reached {k['BEST_TEST_ACC']} on the independent test set "
                                f"(all candidates: {k['MIN_TEST_ACC']} to {k['MAX_TEST_ACC']}).")
    if cross:
        parts = []
        for r in cross["results"]:
            a_in, a_out = r["same_dataset_test"]["accuracy"], r["other_dataset_all_images"]["accuracy"]
            parts.append(f"trained on {r['train_on']}: {pct(a_in)} on its own test images vs {pct(a_out)} on {r['test_on']}")
        drop = max(r["same_dataset_test"]["accuracy"] - r["other_dataset_all_images"]["accuracy"] for r in cross["results"])
        k["CROSS_SENTENCE"] = ("Result: " + "; ".join(parts) + ". " +
            ("Accuracy drops clearly on a dataset the model has never seen, so the main test score is valid for images "
             "similar to these two datasets, not a guarantee for every real forest camera."
             if drop > 0.05 else "The drop on an unseen dataset is small, which suggests the model learned general fire cues."))
    else:
        k["CROSS_SENTENCE"] = ""

    sel_rule = cfg["selection_rule"]
    k["SELECTED_ANSWER"] = (f"**{k['BEST']}.** Rule: {sel_rule}. On validation it reached {k['BEST_VAL_ACC']} accuracy and "
                            f"{k['BEST_VAL_REC']} fire recall. Then, only for reporting, it scored {k['BEST_TEST_ACC']} accuracy, "
                            f"{k['BEST_REC']} fire recall and {k['BEST_F1']} fire F1 on the independent test set. It is "
                            f"{k['BEST_SIZE']} with {k['BEST_PARAMS']} parameters, {k['BEST_MS']} per image on CPU.")
    k["TARGET_ANSWER"] = (f"The target was ≥ 90 % accuracy on an independent test set. The selected {k['BEST']} achieved "
                          f"**{k['BEST_TEST_ACC']}** on {k['TEST_N']} held-out test images ({k['FN']} missed fires, "
                          f"{k['FP']} false alarm(s)). All {k['N_MODELS']} candidates scored between {k['MIN_TEST_ACC']} and "
                          f"{k['MAX_TEST_ACC']}. If the score is very high, be ready to explain why: the UAVs-FFDB scenes are "
                          "very uniform (one site, staged fires), and DeepFire fire images are usually obvious. "
                          "Cross-dataset check - " + k["CROSS_SENTENCE"])
    k["RISK_ANSWER"] = (f"Basic weather (4 inputs): {k['RISK_SEL_W']}, test accuracy {k['RISK_ACC_W']}, F1 {k['RISK_F1_W']} "
                        f"(most important: {k['RISK_TOP_W']}). Weather + FWI (10 inputs): {k['RISK_SEL_F']}, test accuracy "
                        f"{k['RISK_ACC_F']}, F1 {k['RISK_F1_F']} (most important: {k['RISK_TOP_F']}). The test split has "
                        f"only {res['dataset']['test_rows']} days, so each test day changes accuracy by about 1.6 points.")

    for tpl in sorted(TPL.glob("*.md")):
        text = tpl.read_text()
        missing = set(re.findall(r"\{\{([A-Z0-9_]+)\}\}", text)) - set(k)
        if missing:
            sys.exit(f"{tpl.name}: unknown keys {missing}")
        text = re.sub(r"\{\{([A-Z0-9_]+)\}\}", lambda mm: k[mm.group(1)], text)
        dst = ROOT / ("README.md" if tpl.name == "README.md" else f"docs/{tpl.name}")
        dst.write_text(text)
        print("wrote", dst.relative_to(ROOT))


if __name__ == "__main__":
    main()
