"""Tests for the seeded random chain orders of the chained wrapper."""

from __future__ import annotations

from scoringbench.multivariate.wrappers.baselines import chain_orders


def test_chain_orders_are_seeded():
    a = chain_orders(5, 3, seed=42)
    b = chain_orders(5, 3, seed=42)
    assert [o.tolist() for o in a] == [o.tolist() for o in b]
    assert len({tuple(o.tolist()) for o in a}) == 3
    assert all(sorted(o.tolist()) == list(range(5)) for o in a)


def test_chain_orders_do_not_force_identity():
    identity = list(range(4))
    firsts = [chain_orders(4, 3, seed=s)[0].tolist() for s in range(20)]
    assert any(f != identity for f in firsts)
