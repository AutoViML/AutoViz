import matplotlib.pyplot as plt
import pandas as pd
import pytest

from ..AutoViz_Utils import draw_date_vars


def test_regression_time_series_averages_numeric_columns(tmp_path):
    data = pd.DataFrame(
        {
            "date": [2024, 2024, 2025, 2025],
            "value": [2.0, 4.0, 1.0, 9.0],
            "segment": ["a", "b", "a", "b"],
        }
    )

    try:
        draw_date_vars(data, "value", ["date"], ["value"], 2, "png",
                       modeltype="Regression", mk_dir=tmp_path)

        line, = plt.gcf().axes[0].get_lines()
        assert line.get_label() == "value"
        assert list(line.get_ydata()) == [3.0, 5.0]
        assert (tmp_path / "Time_Series_Plots.png").is_file()
    finally:
        plt.close("all")


@pytest.mark.parametrize("labels", [("first", "second"), (0, 1)])
def test_classification_time_series_averages_by_class(tmp_path, labels):
    first, second = labels
    data = pd.DataFrame(
        {
            "date": [2024] * 4 + [2025] * 4,
            "value": [2.0, 4.0, 6.0, 10.0, 1.0, 9.0, 2.0, 6.0],
            "target": [first, first, second, second] * 2,
            "segment": ["a", "b"] * 4,
        }
    )

    try:
        draw_date_vars(data, "target", ["date"], ["value"], 2, "png",
                       modeltype="Classification", mk_dir=tmp_path)

        axes = plt.gcf().axes
        for axis, label, values in zip(axes, labels, ([3.0, 5.0], [8.0, 4.0]), strict=True):
            assert axis.get_title() == f"Time Series plots for target value = {label}"
            line, = [line for line in axis.get_lines() if line.get_label() == "value"]
            assert list(line.get_ydata()) == values
        assert (tmp_path / "Time_Series_Plots.png").is_file()
    finally:
        plt.close("all")
