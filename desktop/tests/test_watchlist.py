from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QColor

from stockvision_desktop import theme
from stockvision_desktop.market_data import Quote
from stockvision_desktop.settings import default_watchlist, load_watchlist, save_watchlist
from stockvision_desktop.watchlist import (
    BASELINE_ROLE,
    CHANGE_PCT,
    COLLAPSED_ROLE,
    COUNT_ROLE,
    GROUP_CHANGE_ROLE,
    HEADER_ROLE,
    LAST,
    SPARKLINE_ROLE,
    TREND,
    WatchlistDelegate,
    WatchlistModel,
)

GROUPS = [("Technology", ["AAPL", "MSFT"]), ("Financials", ["JPM"])]
# Rows: 0 TECHNOLOGY header, 1 AAPL, 2 MSFT, 3 FINANCIALS header, 4 JPM


def color_at(model, row, column):
    return model.data(model.index(row, column), Qt.ForegroundRole)


def test_rows_are_headers_followed_by_their_tickers(qapp):
    model = WatchlistModel(GROUPS)
    assert [model.is_header(r) for r in range(model.rowCount())] == [True, False, False, True, False]
    assert model.tickers() == ["AAPL", "MSFT", "JPM"]
    assert model.groups() == GROUPS
    assert model.group_of("JPM") == "Financials"
    assert model.data(model.index(0, 0), HEADER_ROLE) is True
    assert model.data(model.index(0, 0), COUNT_ROLE) == 2
    assert not model.flags(model.index(0, 0)) & Qt.ItemIsSelectable
    assert model.flags(model.index(1, 0)) & Qt.ItemIsSelectable


def test_plain_ticker_list_becomes_one_group(qapp):
    model = WatchlistModel(["aapl", "AAPL", "msft"])
    assert model.groups() == [("Watchlist", ["AAPL", "MSFT"])]


def test_price_turns_green_on_a_rise_and_red_on_a_fall(qapp):
    model = WatchlistModel([("Tech", ["AAPL", "MSFT", "AMD"])])
    model.update_quotes(
        {
            "AAPL": Quote("AAPL", 101.0, minute_change=0.4, day_change=1.0),
            "MSFT": Quote("MSFT", 399.0, minute_change=-1.2, day_change=-2.0),
            "AMD": Quote("AMD", 150.0, minute_change=0.0, day_change=None),
        }
    )

    assert color_at(model, 1, LAST) == QColor(theme.UP)
    assert color_at(model, 2, LAST) == QColor(theme.DOWN)
    assert color_at(model, 3, LAST) == QColor(theme.NEUTRAL)
    assert model.data(model.index(1, LAST)).endswith("▲")
    assert model.data(model.index(2, LAST)).endswith("▼")
    assert model.data(model.index(2, CHANGE_PCT)) == "-0.50%"
    assert model.data(model.index(3, CHANGE_PCT)) == "—"


def test_header_shows_average_day_change_of_its_group(qapp):
    model = WatchlistModel(GROUPS)
    assert model.data(model.index(0, 0), GROUP_CHANGE_ROLE) is None
    model.update_quotes(
        {
            "AAPL": Quote("AAPL", 102.0, 0.0, 2.0),  # +2%
            "MSFT": Quote("MSFT", 99.0, 0.0, -1.0),  # -1%
        }
    )
    assert abs(model.data(model.index(0, 0), GROUP_CHANGE_ROLE) - 0.5) < 1e-9


def test_sparkline_and_baseline_roles(qapp):
    model = WatchlistModel(["AAPL"])
    model.update_quotes({"AAPL": Quote("AAPL", 101.0, 0.5, 1.0, sparkline=(99.0, 100.0, 101.0))})
    index = model.index(1, TREND)
    assert model.data(index, SPARKLINE_ROLE) == (99.0, 100.0, 101.0)
    assert model.data(index, BASELINE_ROLE) == 100.0  # previous close


def test_delegate_paints_headers_and_cards(qtbot):
    from PySide6.QtWidgets import QListView

    model = WatchlistModel(GROUPS)
    model.update_quotes(
        {
            "AAPL": Quote("AAPL", 101.0, 0.5, 1.0, sparkline=(99.0, 100.0, 101.0)),
            "MSFT": Quote("MSFT", 99.0, -0.5, None),
        }
    )
    view = QListView()
    view.setModel(model)
    view.setSpacing(4)
    view.setItemDelegate(WatchlistDelegate(view))
    qtbot.addWidget(view)
    view.resize(400, 400)
    view.show()
    assert not view.grab().isNull()


def test_price_change_between_polls_flashes_the_row(qapp):
    model = WatchlistModel(["AAPL"])
    model.update_quotes({"AAPL": Quote("AAPL", 100.0, 0.1, 1.0)})
    assert model.data(model.index(1, 0), Qt.BackgroundRole) is None

    model.update_quotes({"AAPL": Quote("AAPL", 99.0, -1.0, 0.0)})
    flash = model.data(model.index(1, 0), Qt.BackgroundRole)
    assert flash is not None and flash.rgb() == QColor(theme.DOWN).rgb()


def test_add_files_tickers_under_their_group_in_sector_order(qapp):
    model = WatchlistModel(GROUPS)
    assert model.add("nvda", "Technology") is True
    assert model.add("NVDA", "Technology") is False
    assert model.groups()[0] == ("Technology", ["AAPL", "MSFT", "NVDA"])

    # A new group is inserted where it belongs in the sector order, not at the end.
    model.add("XOM", "Energy")
    model.add("SPY", "Indices & ETFs")
    assert [name for name, _ in model.groups()] == ["Indices & ETFs", "Technology", "Financials", "Energy"]


def test_removing_last_ticker_removes_its_header(qapp):
    model = WatchlistModel(GROUPS)
    assert model.remove(0) is None  # headers can't be removed directly
    assert model.remove(model.row_of("JPM")) == "JPM"
    assert model.group_names() == ["Technology"]


def test_move_stays_within_the_group(qapp):
    model = WatchlistModel(GROUPS)
    assert model.move(2, -1)
    assert model.tickers() == ["MSFT", "AAPL", "JPM"]
    assert not model.move(1, -1)  # would cross the header
    assert not model.move(2, 1)  # would cross into Financials


def test_move_to_group_keeps_the_quote(qapp):
    model = WatchlistModel(GROUPS)
    model.update_quotes({"MSFT": Quote("MSFT", 400.0, 1.0, 2.0)})
    assert model.move_to_group("MSFT", "Financials")
    assert model.groups() == [("Technology", ["AAPL"]), ("Financials", ["JPM", "MSFT"])]
    assert model.quote("MSFT").price == 400.0


def test_collapse_state(qapp):
    model = WatchlistModel(GROUPS)
    model.set_collapsed("Financials", True)
    assert model.data(model.index(3, 0), COLLAPSED_ROLE) is True
    assert model.collapsed_groups() == ["Financials"]


def test_watchlist_persists_groups(qapp, tmp_path):
    path = str(tmp_path / "prefs.ini")
    settings = QSettings(path, QSettings.IniFormat)
    assert load_watchlist(settings) == default_watchlist()

    save_watchlist(settings, GROUPS)
    assert load_watchlist(QSettings(path, QSettings.IniFormat)) == GROUPS

    save_watchlist(settings, [])
    assert load_watchlist(settings) == []
