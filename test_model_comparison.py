from pathlib import Path

import pandas as pd
import pytest

from model_comparison import compare

PENGUINS = pd.read_csv(Path(__file__).with_name("penguins.csv"))


def test_two_classes():
    results, matrices, classes = compare(PENGUINS, "sex")
    baseline = results.set_index("model").loc["Most common class"]
    assert results.model[0] != "Most common class" and results.f1[0] > baseline.f1 + 0.3
    assert results.cv_f1.is_monotonic_decreasing and results.auc.between(0, 1).all()
    assert classes == ["FEMALE", "MALE"] and {m.sum() for m in matrices.values()} == {67}


def test_more_than_two_classes():
    results, _, classes = compare(PENGUINS, "species")
    assert len(classes) == 3 and results.f1[0] > 0.9 and results.auc[0] > 0.95


def test_bad_input():
    with pytest.raises(ValueError, match="No column"):
        compare(PENGUINS, "price")
    with pytest.raises(ValueError, match="at least 2 classes"):
        compare(PENGUINS.assign(same="x"), "same")
