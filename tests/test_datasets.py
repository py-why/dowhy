import numpy as np

from dowhy.datasets import dataset_from_random_graph, linear_dataset, sales_dataset
from dowhy.graph import build_graph_from_str


def test_when_generating_sales_dataset_then_returns_reasonable_samples():
    sales_df1 = sales_dataset("2021-01-01", "2021-12-31", num_shopping_events=10)
    sales_df2 = sales_dataset(
        "2021-01-01", "2021-12-31", num_shopping_events=10, change_of_price=0.9, page_visitor_factor=0.85
    )

    assert np.sum(sales_df1["Shopping Event?"]) == 10
    assert np.sum(sales_df2["Shopping Event?"]) == 10
    assert np.mean(sales_df1["Profit"]) > np.mean(sales_df2["Profit"])
    assert np.mean(sales_df1["Page Views"]) > np.mean(sales_df2["Page Views"])
    assert np.mean(sales_df1["Sold Units"]) < np.mean(sales_df2["Sold Units"])


def test_linear_dataset_with_binary_treatment():
    """Regression test for gh-1388: treatment_is_binary fails on NumPy >= 2.4."""
    data = linear_dataset(
        beta=10,
        num_common_causes=5,
        num_instruments=2,
        num_samples=100,
        treatment_is_binary=True,
    )
    df = data["df"]
    treatment_col = data["treatment_name"][0]
    assert set(df[treatment_col].unique()).issubset({0, 1})


def test_linear_dataset_with_categorical_treatment():
    """Regression test for gh-1388: treatment_is_category uses the same pattern."""
    data = linear_dataset(
        beta=10,
        num_common_causes=3,
        num_samples=100,
        treatment_is_binary=False,
        treatment_is_category=True,
    )
    df = data["df"]
    treatment_col = data["treatment_name"][0]
    assert set(df[treatment_col].unique()).issubset({0, 1, 2})


def test_linear_dataset_dot_graph_includes_common_cause_to_frontdoor_edges():
    """The dot graph must contain the same edges as the gml graph, including W -> FD edges."""
    data = linear_dataset(
        beta=10,
        num_common_causes=2,
        num_samples=100,
        num_frontdoor_variables=1,
    )
    dot_graph = build_graph_from_str(data["dot_graph"])
    gml_graph = build_graph_from_str(data["gml_graph"])

    assert data["dot_graph"].rstrip().endswith("}")
    assert dot_graph.has_edge("W0", "FD0")
    assert dot_graph.has_edge("W1", "FD0")
    assert set(dot_graph.edges()) == set(gml_graph.edges())


def test_dataset_from_random_graph_prob_type_of_data_order():
    """prob_type_of_data is documented as (discrete, binary, continuous)."""
    num_vars = 8

    all_discrete = dataset_from_random_graph(num_vars=num_vars, num_samples=50, prob_type_of_data=(1, 0, 0))
    assert len(all_discrete["discrete_columns"]) == num_vars
    assert all_discrete["binary_columns"] == []
    assert all_discrete["continuous_columns"] == []

    all_binary = dataset_from_random_graph(num_vars=num_vars, num_samples=50, prob_type_of_data=(0, 1, 0))
    assert len(all_binary["binary_columns"]) == num_vars
    assert all_binary["continuous_columns"] == []
    assert set(np.unique(all_binary["df"].to_numpy())).issubset({0, 1})

    all_continuous = dataset_from_random_graph(num_vars=num_vars, num_samples=50, prob_type_of_data=(0, 0, 1))
    assert len(all_continuous["continuous_columns"]) == num_vars
    assert all_continuous["binary_columns"] == []
    assert all_continuous["discrete_columns"] == []
