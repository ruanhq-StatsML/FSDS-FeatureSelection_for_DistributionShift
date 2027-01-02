"""Checks for the raw-book and raw-trade 30-second join."""
import numpy as np
import pandas as pd
import pytest

from joined_bars import build_bars


def _book(*rows):
    # Equal bid and ask sizes make WAP equal to mid.
    return pd.DataFrame([(g, t, m-.01, m+.01, d//2, d//2) for g, t, m, d in rows],
                        columns=["time_id", "seconds_in_bucket", "bid_price1",
                                 "ask_price1", "bid_size1", "ask_size1"])


def _trade(*rows):
    return pd.DataFrame([(g, t, 100.01, size, 2) for g, t, size in rows],
                        columns=["time_id", "seconds_in_bucket", "price",
                                 "size", "order_count"]).astype(
        {"time_id": "int64", "seconds_in_bucket": "int64", "price": "float64",
         "size": "int64", "order_count": "int64"})


def test_quote_movement_without_trades_and_carry():
    book = _book((5, 330, 102, 400), (5, 300, 100, 100), (5, 310, 101, 200))
    bars = build_bars(book, _trade(), 96, view="late").set_index("bar_id").sort_index()
    assert bars.index.tolist() == list(range(10))
    assert not bars.has_trade.any() and bars.has_book.all()
    assert (bars[["volume", "orders", "active_share", "trade_rv"]] == 0).all().all()
    assert bars.pressure.isna().all()
    assert bars.book_updates.tolist() == [2, 1] + [0]*8
    assert (bars.book_seconds == 30).all()
    assert bars.depth.iloc[0] == pytest.approx((10*100 + 20*200)/30)
    assert (bars.depth.iloc[1:] == 400).all()
    # The quote at second 330 contributes exactly once, to the second bar.
    expected = np.r_[1e4*np.log([101/100, 102/101]), np.zeros(8)]
    for name in ("mid_rv", "wap_rv"):
        np.testing.assert_allclose(bars[name], expected, atol=1e-7)


@pytest.mark.parametrize("view,begin", [("early", 0), ("late", 300)])
def test_half_and_bar_boundaries(view, begin):
    times = [0, 29, 30, 299, 300, 329, 330, 599]
    book = _book(*[(7, t, 100, 100) for t in times])
    trade = _trade(*[(7, t, t+1) for t in reversed(times)]).assign(stock_id=96)
    bars = build_bars(book, trade, 96, view=view).set_index("bar_id").sort_index()
    assert bars.volume.tolist() == [2*begin+31, begin+31] + [0]*7 + [begin+300]
    assert bars.orders.sum() == 8 and bars.has_trade.sum() == 3
    assert bars.active_share.iloc[0] == pytest.approx(2/30)
    assert bars.pressure.iloc[1] == pytest.approx((begin+31)/100)


@pytest.mark.parametrize("view,begin", [("early", 0), ("late", 300)])
def test_pressure_uses_strictly_prior_quote(view, begin):
    book = _book((3, begin, 100, 200), (3, begin+30, 101, 800))
    trade = _trade((3, begin, 15), (3, begin+30, 20))
    bars = build_bars(book, trade, 96, view=view).set_index("bar_id")
    assert bars.loc[0, "volume"] == 15 and pd.isna(bars.loc[0, "pressure"])
    assert bars.loc[1, "pressure"] == pytest.approx(20/200)


def test_sparse_union_and_no_cross_bucket_or_future_fill():
    book = _book((4, 299, 100, 900), (4, 335, 101, 200), (71, 300, 100, 600))
    trade = _trade((4, 300, 10), (19, 364, 15), (4, 336, 20))
    raw = build_bars(book, trade, 96, view="late")
    assert raw.stock_id.eq(96).all() and len(raw) == 30
    bars = raw.set_index(["time_id", "bar_id"], verify_integrity=True).sort_index()
    first, later = bars.loc[(4, 0)], bars.loc[(4, 1)]
    assert first.has_trade and not first.has_book and first.volume == 10
    assert first.book_seconds == 0 and pd.isna(first.depth) and pd.isna(first.pressure)
    assert later.book_seconds == 25 and later.depth == pytest.approx(200)
    assert later.pressure == pytest.approx(.1)
    assert not bars.loc[19].has_book.any() and bars.loc[19].depth.isna().all()
    assert bars.loc[19].volume.sum() == 15 and bars.loc[19].pressure.isna().all()
    assert bars.loc[71].has_book.all() and not bars.loc[71].has_trade.any()


def test_late_data_cannot_change_early_bars():
    book = _book((8, 0, 100, 200), (8, 301, 120, 420))
    trade = _trade((8, 5, 42), (8, 300, 4000))
    pd.testing.assert_frame_equal(
        build_bars(book, trade, 96, view="early"),
        build_bars(book.iloc[:1], trade.iloc[:1], 96, view="early"), check_exact=True)


def test_trade_only_input():
    bars = build_bars(_book(), _trade((9, 301, 10)), 96, view="late")
    assert len(bars) == 10 and bars.volume.sum() == 10
    assert not bars.has_book.any() and bars.pressure.isna().all()


@pytest.mark.parametrize("source", ["book", "trade"])
def test_reject_duplicate_seconds(source):
    data = dict(book=_book((1, 300, 100, 400)), trade=_trade((1, 301, 20)))
    data[source] = pd.concat([data[source]] * 2, ignore_index=True)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        build_bars(**data, stock_id=96, view="late")


def test_build_panel_joined_masks_and_order():
    from joined_bars import build_panel, FEATURES
    book = build_bars(_book((8, 310, 100, 350)), _trade(), 96)
    trade = build_bars(_book(), _trade((8, 331, 30)), 97)
    bars = pd.concat([trade, book], ignore_index=True).sample(frac=1, random_state=8)
    x, keys, mask = build_panel(bars)
    assert x.shape == (2, 10, 21)
    assert keys.stock_id.tolist() == [96, 97]
    assert x[0, 0, FEATURES.index("depth")] == 350
    assert x[1, 1, FEATURES.index("volume")] == 30
    assert mask[0].all() and mask[1].sum() == 1 and mask[1, 1]
    with pytest.raises(ValueError):
        build_panel(bars.iloc[1:])
    with pytest.raises(ValueError):
        build_panel(pd.concat([book, trade.assign(view="early")]))


def test_empty_view():
    bars = build_bars(_book((5, 14, 100, 400)), _trade(), 96, "late")
    assert bars.empty and "has_trade" in bars


def test_coverage_and_signed_flow():
    book = _book((1, 300, 100, 100), (1, 302, 101, 400))
    trade = _trade((1, 300, 80), (1, 302, 150), (1, 303, 40))
    first = build_bars(book, trade, 96).iloc[0]
    assert first.volume == 270 and first.trade_seconds == 3 and first.matched_seconds == 2
    assert first.flow_imbalance == pytest.approx(110/190)
    assert first.pressure == pytest.approx(.8)
    assert first.signed_pressure == pytest.approx(.7)
    assert first.high_pressure_rate == pytest.approx(.5)
    assert first.trade_rv == pytest.approx(1e4 * np.log(101/100))



def test_book_weight_only_changes_levels():
    from joined_bars import BOOK_LEVELS
    book = _book((9, 300, 101, 100), (9, 329, 102, 400), (9, 345, 102, 600))
    default = build_bars(book, _trade(), 96)
    alt = build_bars(book, _trade(), 96, book_weight="snapshot")
    assert default.depth.iat[0] == pytest.approx(110)
    assert alt.depth.iat[0] == pytest.approx(250)
    assert alt.depth.iat[1] == 500  # carried quote and new quote
    assert alt.depth.iat[2] == 600
    pd.testing.assert_frame_equal(default.drop(columns=BOOK_LEVELS),
                                  alt.drop(columns=BOOK_LEVELS), check_exact=True)


def test_pressure_weight_only_changes_means():
    from joined_bars import PRESSURE_MEANS
    book = _book((8, 300, 100, 100), (8, 302, 101, 200))
    trade = _trade((8, 300, 999), (8, 302, 10), (8, 303, 90))
    a = build_bars(book, trade, 96)
    b = build_bars(book, trade, 96, pressure_weight="volume")
    assert a.pressure.iat[0] == pytest.approx((.1 + .45) / 2)
    assert b.pressure.iat[0] == pytest.approx((10*.1 + 90*.45) / 100)
    assert b.signed_pressure.iat[0] == pytest.approx((10*.1 - 90*.45) / 100)
    assert b.volume.iat[0] == 1099
    pd.testing.assert_frame_equal(a.drop(columns=PRESSURE_MEANS),
                                  b.drop(columns=PRESSURE_MEANS), check_exact=True)
    assert build_bars(book, _trade(), 96, pressure_weight="volume").pressure.isna().all()
    assert build_bars(book, _trade((8, 300, 19)), 96, pressure_weight="volume").pressure.isna().all()


@pytest.mark.parametrize("arg", ["book_weight", "pressure_weight"])
def test_unknown_weight(arg):
    with pytest.raises(ValueError, match=arg):
        build_bars(_book(), _trade(), 96, **{arg: "unsupported"})
