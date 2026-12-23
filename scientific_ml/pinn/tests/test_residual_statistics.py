import pytest
import torch

from scientific_ml.pinn.residual_statistics import (
    calculate_residual_statistics,
)


def test_residual_statistics():

    residuals = torch.tensor(
        [1.0, -1.0, 2.0, -2.0]
    )

    results = calculate_residual_statistics(residuals)

    assert results["residual_count"] == 4

    assert results["residual_mean"] == pytest.approx(0.0)

    assert results["residual_std"] == pytest.approx(
        (2.5) ** 0.5
    )

    assert results["residual_mae"] == pytest.approx(1.5)

    assert results["residual_rmse"] == pytest.approx(
        (2.5) ** 0.5
    )

    assert results["residual_max_absolute"] == pytest.approx(2.0)


def test_empty_residuals_rejected():

    with pytest.raises(ValueError):

        calculate_residual_statistics(torch.tensor([]))


def test_non_finite_residuals_rejected():

    residuals = torch.tensor([1.0, float("nan")])

    with pytest.raises(ValueError):

        calculate_residual_statistics(residuals)


def test_single_residual():

    results = calculate_residual_statistics(
        torch.tensor([3.0])
    )

    assert results["residual_count"] == 1
    assert results["residual_mean"] == pytest.approx(3.0)
    assert results["residual_std"] == pytest.approx(0.0)
    assert results["residual_mae"] == pytest.approx(3.0)
    assert results["residual_rmse"] == pytest.approx(3.0)
