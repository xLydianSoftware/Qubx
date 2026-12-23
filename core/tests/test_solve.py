import numpy as np
import pytest
from qx.solve import OPTIMAL, rebalance

HARD = np.inf


def problem(seed, n=60, m=6):
    r = np.random.default_rng(seed)
    held = np.where(r.random(n) < 0.4, r.uniform(0, 0.1, n), 0.0)
    lower = np.where(r.random(n) < 0.2, 0.5 * held, 0.0)
    upper = np.where(r.random(n) < 0.1, 0.7 * held + 1e-3, np.maximum(held, 0.1))
    rows = np.vstack([-np.ones(n), r.normal(size=(m - 1, n))])
    floor = np.append(-1.0, rows[1:] @ held - 0.02)
    price = np.append(HARD, np.full(m - 1, 1e3))
    return r.normal(5, 15, n), r.uniform(1, 10, n), r.uniform(0, 40, n), held, lower, upper, rows, floor, price


def test_one_weight_by_hand():
    one = np.ones(1)
    no_rows = np.zeros((0, 1)), np.zeros(0), np.zeros(0)
    # value 9 less cost 3 meets the marginal impact 1.5 x 20 x sqrt(w) at w = 0.04
    w, _, status = rebalance(9 * one, 3 * one, 20 * one, 0 * one, 0 * one, one, *no_rows)
    assert status == OPTIMAL
    assert abs(w[0] - 0.04) < 1e-8
    # a value within the cost of trading leaves the held weight
    w, _, _ = rebalance(2 * one, 3 * one, 20 * one, 0.3 * one, 0 * one, one, *no_rows)
    assert abs(w[0] - 0.3) < 1e-8


def test_a_box_away_from_the_held_weight_forces_the_trade():
    one = np.ones(1)
    no_rows = np.zeros((0, 1)), np.zeros(0), np.zeros(0)
    w, _, _ = rebalance(50 * one, one, one, 0.3 * one, 0 * one, 0.1 * one, *no_rows)
    assert abs(w[0] - 0.1) < 1e-8


def test_the_solution_is_optimal():
    """The optimality conditions, checked from outside: no weight gains from moving at the rows' shadow prices."""
    for seed in range(50):
        value, cost, impact, held, lower, upper, rows, floor, price = problem(seed)
        w, y, status = rebalance(value, cost, impact, held, lower, upper, rows, floor, price)
        assert status == OPTIMAL
        assert (w >= lower - 1e-12).all() and (w <= upper + 1e-12).all()
        short = np.maximum(floor - rows @ w, 0.0)
        assert short[0] < 1e-9
        assert (y >= 0).all() and (y <= price + 1e-6).all()
        assert (y * np.maximum(rows @ w - floor, 0.0)).max() < 1e-6
        assert ((price[1:] - y[1:]) * short[1:]).max() < 1e-6

        net = value + y @ rows
        best = lagrangian(net, cost, impact, held, w)
        for x in np.linspace(lower, upper, 201):
            assert (lagrangian(net, cost, impact, held, x) <= best + 1e-6).all()


def lagrangian(net, cost, impact, held, w):
    move = np.abs(w - held)
    return net * w - cost * move - impact * move**1.5


def test_arrays_that_do_not_fit_raise():
    value, *rest, rows, floor, price = problem(0)
    with pytest.raises(ValueError, match="one value per weight"):
        rebalance(value[:-1], *rest, rows, floor, price)
    with pytest.raises(ValueError, match="a floor and a price each"):
        rebalance(value, *rest, rows, floor[:-1], price)
