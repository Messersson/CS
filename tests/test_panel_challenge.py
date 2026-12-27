import pytest
from cs_quant.panel_challenge import replay


def test_next_open_and_seven_calendar_day_lock():
    bars = {'2026-01-01': {'a': (1, 1)}, '2026-01-02': {'a': (10, 10)},
            '2026-01-08': {'a': (100, 100)}, '2026-01-09': {'a': (11, 11)}}
    stats = replay({'2026-01-01': ['a']}, bars, topk=1, cash=105, fee=.1, slip=0)
    assert stats['buys'] == stats['sells'] == 1
    assert stats['net_return'] == pytest.approx(104/105-1)


def test_missing_open_is_not_a_fill():
    stats = replay({'2026-01-01':['a']}, {'2026-01-02':{'a':(0,10)}}, topk=1)
    assert stats['unavailable'] == 1
    assert stats['buys'] == 0
    assert stats['net_return'] == 0


def test_retention_and_fee_attribution():
    signals = {'2026-01-01':['a'], '2026-01-08':['a']}
    prices = {d:{'a':(10,10)} for d in ['2026-01-02','2026-01-09','2026-01-16']}
    roll = replay(signals, prices, topk=1, cash=1000)
    hold = replay(signals, prices, topk=1, cash=1000, retain=True)
    assert hold['held'] == hold['buys'] == hold['sells'] == 1
    assert roll['sells'] == 2
    for run in (roll,hold):
        assert run['gross_pnl'] == 0
        assert 1000*run['net_return'] == pytest.approx(-run['fees']-run['slippage'])
    assert hold['net_return'] > roll['net_return']
