"""Create the three project notebooks (they are executed afterwards with nbconvert).

The notebooks call the same functions as the src/ modules, so there is one source of
truth. Heavy CNN training is done by `python -m src.model_training --all`; notebook 02
loads its saved results and re-evaluates the selected model on the test split.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "notebooks"
NB.mkdir(exist_ok=True)

SETUP = """import os, sys, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
sys.path.insert(0, os.path.abspath('..'))
os.chdir(os.path.abspath('..'))
import numpy as np, pandas as pd
from IPython.display import Image, display, Markdown
from src import config as C"""


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return n


nb1 = nb([
    ("md", "# 01 - Dataset exploration\nForestGuard AI · UAVs-FFDB + DeepFire image datasets.\n\n"
           "The full pipeline is `python -m src.data_preprocessing` (inventory, corruption check, duplicate "
           "grouping, leakage-safe split, resizing, EDA). This notebook inspects its outputs."),
    ("code", SETUP),
    ("code", "df = pd.read_csv(C.SPLITS_CSV)\nprint(df.shape)\ndf.head()"),
    ("md", "## Images per source and class"),
    ("code", "pd.crosstab([df.source, df.orig_class], df.label.map({0:'No Fire',1:'Fire'}), margins=True)"),
    ("code", "display(Image(filename='outputs/dataset_analysis/class_distribution.png'))\n"
             "display(Image(filename='outputs/dataset_analysis/uav_original_classes.png'))"),
    ("md", "## Class imbalance"),
    ("code", "vc = df.label.value_counts(); print(vc.rename({0:'No Fire',1:'Fire'}))\n"
             "print('Fire : No Fire ratio =', round(vc[1]/vc[0], 3))"),
    ("md", "## Image dimensions and colour modes"),
    ("code", "print(df.groupby('source')[['width','height']].describe().T)\nprint(df['mode'].value_counts())\n"
             "display(Image(filename='outputs/dataset_analysis/image_dimensions.png'))"),
    ("md", "## Corrupted files and duplicates"),
    ("code", "s = json.load(open('outputs/dataset_analysis/dataset_summary.json'))\n"
             "{k: s[k] for k in ['corrupted_images','exact_duplicates','near_duplicate_pairs_cos_ge_0_95','n_groups','largest_group']}"),
    ("md", "## Leakage-safe split\nNear-duplicate groups never cross splits:"),
    ("code", "print('max splits per group:', df.groupby('group_id').split.nunique().max())\n"
             "print('max splits per identical file:', df.groupby('md5').split.nunique().max())\n"
             "pd.crosstab([df.split, df.source], df.label.map({0:'No Fire',1:'Fire'}))"),
    ("code", "display(Image(filename='outputs/dataset_analysis/split_distribution.png'))"),
    ("md", "## Sample images and brightness"),
    ("code", "display(Image(filename='outputs/dataset_analysis/sample_images.png'))\n"
             "display(Image(filename='outputs/dataset_analysis/brightness_distribution.png'))"),
])

nb2 = nb([
    ("md", "# 02 - Model training and comparison\nTraining command (CPU, ~1 h for all four models):\n\n"
           "```\npython -m src.model_training --all\npython -m src.model_evaluation\n```\n"
           "This notebook loads the saved results, compares the candidates and re-checks the selected model on the "
           "independent test split."),
    ("code", SETUP),
    ("code", "from src.model_evaluation import load_all_results, comparison_table, select_best\n"
             "res = load_all_results()\ntable = comparison_table(res)\ntable.round(4)"),
    ("md", "## Selection (validation data only)"),
    ("code", "best = select_best(res)\ncfg = json.load(open('models/model_config.json'))\n"
             "print('Selected:', best['architecture'])\nprint(cfg['selection_rule'])"),
    ("md", "## Test-set comparison"),
    ("code", "display(Image(filename='outputs/model_comparison/test_metrics_comparison.png'))\n"
             "display(Image(filename='outputs/model_comparison/speed_vs_f1.png'))"),
    ("md", "## Training vs validation curves"),
    ("code", "display(Image(filename='outputs/model_comparison/training_curves_all.png'))"),
    ("md", "## Re-evaluate the saved best model on the test split"),
    ("code", "from src.fire_detection import load_model_and_config, preprocess_batch, load_image\n"
             "from src.model_evaluation import compute_metrics\n"
             "model, cfg = load_model_and_config()\ndf = pd.read_csv(C.SPLITS_CSV); te = df[df.split=='test']\n"
             "X = np.stack([load_image(p) for p in te.processed_path]).astype('float32')\n"
             "p = model.predict(preprocess_batch(X, cfg['architecture']), verbose=0).ravel()\n"
             "m = compute_metrics(te.label.values, p)\nprint(m['classification_report'])\n"
             "print('Confusion matrix [rows=true NoFire,Fire]:', m['confusion_matrix'])"),
    ("code", "for src_name in ['DeepFire','UAVs-FFDB']:\n    k = (te.source==src_name).values\n"
             "    mm = compute_metrics(te.label.values[k], p[k])\n"
             "    print(src_name, 'n =', mm['n'], 'accuracy =', round(mm['accuracy'],4), 'fire recall =', round(mm['recall_fire'],4))"),
    ("md", "## Misclassified test images"),
    ("code", "import matplotlib.pyplot as plt\nwrong = np.where((p>=0.5).astype(int) != te.label.values)[0]\n"
             "print(len(wrong), 'misclassified')\nn = min(len(wrong), 8)\nif n:\n"
             "    fig, ax = plt.subplots(1, n, figsize=(2.6*n, 3), squeeze=False)\n"
             "    for a, i in zip(ax[0], wrong[:n]):\n        a.imshow(X[i].astype('uint8')); a.axis('off')\n"
             "        a.set_title(f\"true {C.CLASS_NAMES[te.label.values[i]]}\\nP(fire)={p[i]:.2f}\", fontsize=8)\n    plt.show()"),
    ("md", "## Grad-CAM"),
    ("code", "display(Image(filename='outputs/gradcam/gradcam_examples.png'))"),
])

nb3 = nb([
    ("md", "# 03 - Environmental risk assessment\nUCI Algerian Forest Fires dataset (244 days, 2 regions, 2012)."),
    ("code", SETUP),
    ("code", "from src.risk_prediction import load_algerian, train, assess_risk, WEATHER, FWI\n"
             "df = load_algerian(); print(df.shape); df.head()"),
    ("md", "## Data quality\nOne malformed row (`14.6 9`) is repaired inside `load_algerian`. Missing values:"),
    ("code", "print(df[WEATHER+FWI].isna().sum().sum())\ndf[WEATHER+FWI].describe().T.round(2)"),
    ("code", "pd.crosstab(df.region, df.Classes, margins=True)"),
    ("md", "## Train and compare models (5-fold CV on the training split, then held-out test)"),
    ("code", "res = train()"),
    ("code", "rows=[]\nfor fs, r in res['feature_sets'].items():\n    for n, v in r['models'].items():\n"
             "        rows.append({'features':fs,'model':n,'cv_f1':v['cv_f1_mean'],'test_acc':v['test']['accuracy'],"
             "'test_f1':v['test']['f1_fire'],'selected':n==r['selected']})\npd.DataFrame(rows).round(4)"),
    ("code", "for f in ['feature_distributions','correlation_matrix','confusion_matrix_weather','feature_importance_weather',"
             "'confusion_matrix_weather_fwi','feature_importance_weather_fwi']:\n"
             "    display(Image(filename=f'outputs/environmental/{f}.png'))"),
    ("md", "## Example predictions"),
    ("code", "for v in [{'Temperature':38,'RH':30,'Ws':18,'Rain':0}, {'Temperature':26,'RH':80,'Ws':14,'Rain':5}]:\n"
             "    r = assess_risk(v); print(v, '->', r['risk_category'], round(r['probability_fire_conditions'],3))"),
])

for name, n in [("01_dataset_exploration.ipynb", nb1), ("02_model_training_comparison.ipynb", nb2),
                ("03_environmental_risk_assessment.ipynb", nb3)]:
    nbf.write(n, NB / name)
print("notebooks written")
