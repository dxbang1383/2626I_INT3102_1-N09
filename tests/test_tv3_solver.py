"""[TV3] Unit tests cho Complex LU, Sparse LU và condition number."""

import numpy as np
import pytest
from scipy import sparse

from src.solver import (
    compute_condition_number,
    custom_complex_lu_solve,
    sparse_ac_solve,
)


def _assert_solution(M, b, x):
    assert x.shape == (len(b),)
    assert np.iscomplexobj(x)
    assert np.allclose(M @ x, b, rtol=1e-10, atol=1e-10)


def test_custom_lu_solves_complex_system():
    M = np.array([[2 + 1j, 1 - 2j], [3j, 4 + 0.5j]], dtype=complex)
    expected = np.array([1 - 1j, 2 + 0.5j])
    b = M @ expected
    actual = custom_complex_lu_solve(M, b)
    _assert_solution(M, b, actual)
    assert np.allclose(actual, expected)


def test_custom_lu_uses_partial_pivoting_when_first_pivot_is_zero():
    M = np.array([[0, 1 + 1j], [2 - 1j, 3]], dtype=complex)
    expected = np.array([2 + 1j, -1j])
    b = M @ expected
    actual = custom_complex_lu_solve(M, b)
    _assert_solution(M, b, actual)
    assert np.allclose(actual, expected)


def test_custom_lu_accepts_column_rhs():
    M = np.array([[3 + 1j, 1], [1j, 2 - 1j]], dtype=complex)
    expected = np.array([1 + 2j, -2 + 1j])
    actual = custom_complex_lu_solve(M, (M @ expected).reshape(-1, 1))
    assert actual.shape == (2,)
    assert np.allclose(actual, expected)


def test_custom_lu_singular_matrix_raises():
    M = np.array([[1, 2], [2, 4]], dtype=complex)
    with pytest.raises(np.linalg.LinAlgError):
        custom_complex_lu_solve(M, np.array([1, 2]))


@pytest.mark.parametrize(
    "M,b",
    [
        (np.ones((2, 3)), np.ones(2)),
        (np.eye(2), np.ones(3)),
        (np.array([]), np.array([])),
    ],
)
def test_custom_lu_rejects_invalid_shapes(M, b):
    with pytest.raises(ValueError):
        custom_complex_lu_solve(M, b)


def test_sparse_lu_solves_sparse_complex_system():
    M = sparse.csc_matrix(
        np.array(
            [[5 + 1j, 0, 1j], [0, 4 - 2j, 1], [1j, 1, 6 + 0j]],
            dtype=complex,
        )
    )
    expected = np.array([1 + 1j, 2 - 1j, -0.5j])
    b = M @ expected
    actual = sparse_ac_solve(M, b)
    _assert_solution(M, b, actual)
    assert np.allclose(actual, expected)


def test_sparse_lu_accepts_dense_matrix_and_column_rhs():
    M = np.array([[2 + 1j, 1], [1j, 3 - 1j]], dtype=complex)
    expected = np.array([1j, 2 - 1j])
    actual = sparse_ac_solve(M, (M @ expected).reshape(-1, 1))
    assert actual.shape == (2,)
    assert np.allclose(actual, expected)


def test_sparse_lu_singular_matrix_raises():
    M = sparse.csc_matrix([[1, 2], [2, 4]], dtype=complex)
    with pytest.raises(np.linalg.LinAlgError):
        sparse_ac_solve(M, np.array([1, 2]))


def test_condition_number_matches_numpy():
    M = np.array([[4 + 1j, 1], [2j, 3 - 1j]], dtype=complex)
    assert np.isclose(compute_condition_number(M), np.linalg.cond(M))


def test_condition_number_identity_is_one():
    assert np.isclose(compute_condition_number(np.eye(4)), 1.0)


def test_condition_number_singular_matrix_is_infinite():
    M = np.array([[1, 2], [2, 4]], dtype=complex)
    assert np.isinf(compute_condition_number(M))


def test_sparse_condition_number_is_finite_and_at_least_one():
    M = sparse.diags([2 + 1j, 3 - 1j, 5 + 0j], format="csc", dtype=complex)
    value = compute_condition_number(M)
    assert np.isfinite(value)
    assert value >= 1.0


def test_condition_number_rejects_non_square_matrix():
    with pytest.raises(ValueError):
        compute_condition_number(np.ones((2, 3)))


def test_sparse_condition_number_singular_matrix_is_infinite():
    M = sparse.csc_matrix([[1, 2], [2, 4]], dtype=complex)
    assert np.isinf(compute_condition_number(M))


def test_custom_lu_matches_numpy_on_random_complex_systems():
    rng = np.random.default_rng(20261208)
    for n in (2, 3, 5, 10):
        M = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        M += (n + 1) * np.eye(n)  # tăng khả năng điều kiện tốt
        expected = rng.normal(size=n) + 1j * rng.normal(size=n)
        b = M @ expected
        actual = custom_complex_lu_solve(M, b)
        assert np.allclose(actual, np.linalg.solve(M, b), rtol=1e-10, atol=1e-10)
