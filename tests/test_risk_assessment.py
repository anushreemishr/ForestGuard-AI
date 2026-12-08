"""Environmental risk module: data cleaning, valid/invalid input, model output."""
import pytest

from src.risk_prediction import (FEATURE_SETS, assess_risk, load_algerian, load_bundle,
                                 risk_category)

BASIC = {"Temperature": 32, "RH": 55, "Ws": 15, "Rain": 0}


def test_dataset_cleaning():
    df = load_algerian()
    assert len(df) == 244 and df.fire.sum() == 138
    assert df[["Temperature", "RH", "Ws", "Rain", "FFMC", "DMC", "DC", "ISI", "BUI", "FWI"]].notna().all().all()
    row = df[(df.region == "Sidi-Bel Abbes") & (df.day == 14) & (df.month == 7)].iloc[0]
    assert row.DC == 14.6 and row.ISI == 9 and row.BUI == 12.5 and row.FWI == 10.4


def test_model_bundle_loads():
    b = load_bundle()
    assert set(b["models"]) == set(FEATURE_SETS)


@pytest.mark.parametrize("fs", list(FEATURE_SETS))
def test_valid_input_returns_category(fs):
    vals = dict(BASIC, FFMC=80, DMC=12, DC=40, ISI=4, BUI=14, FWI=5)
    r = assess_risk(vals, fs)
    assert 0.0 <= r["probability_fire_conditions"] <= 1.0
    assert r["risk_category"] in {"Low", "Moderate", "High"}
    assert len(r["factors"]) == len(FEATURE_SETS[fs])


def test_dangerous_vs_safe_conditions():
    hot = assess_risk({"Temperature": 40, "RH": 25, "Ws": 20, "Rain": 0})
    wet = assess_risk({"Temperature": 23, "RH": 88, "Ws": 12, "Rain": 8})
    assert hot["probability_fire_conditions"] > wet["probability_fire_conditions"]
    assert wet["risk_category"] == "Low"


@pytest.mark.parametrize("bad", [
    {"Temperature": 32, "RH": 150, "Ws": 15, "Rain": 0},      # humidity > 100 %
    {"Temperature": 32, "RH": 50, "Ws": 15, "Rain": -1},      # negative rain
    {"Temperature": "hot", "RH": 50, "Ws": 15, "Rain": 0},    # not a number
    {"Temperature": 32, "RH": 50, "Ws": 15},                  # missing value
    {"Temperature": float("nan"), "RH": 50, "Ws": 15, "Rain": 0},
])
def test_invalid_input_rejected(bad):
    with pytest.raises(ValueError):
        assess_risk(bad)


def test_out_of_training_range_warns():
    r = assess_risk({"Temperature": 50, "RH": 10, "Ws": 15, "Rain": 0})
    assert any("outside the training data range" in w for w in r["warnings"])


def test_unknown_feature_set():
    with pytest.raises(ValueError):
        assess_risk(BASIC, "satellite")


def test_risk_category_bins():
    assert risk_category(0.1) == "Low" and risk_category(0.5) == "Moderate" and risk_category(0.9) == "High"
