import numpy as np
import pandas as pd
import pytest

from dowhy import CausalModel


@pytest.mark.parametrize("instruments", [["binary"], ["continuous"], ["binary", "continuous"]])
def test_iv_effect_scales_with_the_treatment_change(instruments):
    rng = np.random.default_rng(0)
    n = 5000
    data = pd.DataFrame({"binary": rng.integers(0, 2, n), "continuous": rng.normal(size=n)})
    confounder = rng.normal(size=n)
    data["x"] = 1.5 * data["binary"] + 1.5 * data["continuous"] + confounder + rng.normal(size=n)
    data["y"] = 2 * data["x"] + confounder + rng.normal(size=n)

    edges = "".join(f"{z}->x;" for z in instruments)
    model = CausalModel(data, treatment="x", outcome="y", graph="digraph{" + edges + "x->y;U->x;U->y;}")
    estimand = model.identify_effect(proceed_when_unidentifiable=True)

    def effect(control_value, treatment_value):
        return model.estimate_effect(
            estimand,
            method_name="iv.instrumental_variable",
            control_value=control_value,
            treatment_value=treatment_value,
        ).value

    assert effect(0, 1) == pytest.approx(2, abs=0.2)
    assert effect(0, 10) == pytest.approx(10 * effect(0, 1))
    assert effect(1, 0) == pytest.approx(-effect(0, 1))


def test_iv_effect_with_one_value_per_treatment():
    rng = np.random.default_rng(0)
    n = 5000
    data = pd.DataFrame({"z1": rng.normal(size=n), "z2": rng.normal(size=n)})
    confounder = rng.normal(size=n)
    data["x1"] = data["z1"] + confounder + rng.normal(size=n)
    data["x2"] = data["z2"] + confounder + rng.normal(size=n)
    data["y"] = 2 * data["x1"] + 5 * data["x2"] + confounder + rng.normal(size=n)

    graph = "digraph{z1->x1;z2->x2;x1->y;x2->y;U->x1;U->x2;U->y;}"
    model = CausalModel(data, treatment=["x1", "x2"], outcome="y", graph=graph)
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(
        estimand, method_name="iv.instrumental_variable", control_value=[0, 0], treatment_value=[3, 1]
    )

    assert estimate.value == pytest.approx(3 * 2 + 5, abs=0.5)
