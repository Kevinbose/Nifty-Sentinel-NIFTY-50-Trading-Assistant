"""Trader book: the Telegram slot follows the trader's taps (every case the user specified)."""
from src.ops.books import TraderBook


def fb(*pairs):
    return [{"signal_id": s, "action": a, "ts": "2026-12-09T10:00:00+05:30"} for s, a in pairs]


def test_skipped_frees_slot():
    b = TraderBook()
    assert b.on_signal("a") == "send"
    b.apply_feedback(fb(("a", "skipped")))
    assert b.on_signal("b") == "send"


def test_took_holds_next_signal_until_exited():
    b = TraderBook()
    b.on_signal("a")
    recs = fb(("a", "took"))
    b.apply_feedback(recs)
    assert b.on_signal("b") != "send"                     # held: he's in a trade
    assert ("b", "you're in a trade (tapped Took it)") in b.held
    recs += fb(("a", "exited"))
    b.apply_feedback(recs)
    assert b.on_signal("c") == "send"


def test_took_then_target_frees_slot_and_notifies():
    b = TraderBook()
    b.on_signal("a")
    b.apply_feedback(fb(("a", "took")))
    assert b.on_close("a", "target") is True              # tell him "your trade hit its target"
    assert b.in_trade() is None
    assert b.on_signal("b") == "send"


def test_no_tap_counts_as_skipped_when_next_signal_arrives():
    b = TraderBook()
    b.on_signal("a")
    assert b.on_signal("b") == "send"
    assert b.decision["a"] == "no_tap"
    assert b.label("a").startswith("No tap")


def test_late_took_is_accepted_and_holds_if_trade_live():
    b = TraderBook()
    b.on_signal("a")
    b.on_signal("b")                                      # a -> no_tap
    b.apply_feedback(fb(("a", "took")))                   # late tap on the first card
    assert b.decision["a"] == "took"
    assert b.in_trade() == "a"
    assert b.on_signal("c") != "send"


def test_closed_trade_does_not_notify_if_skipped():
    b = TraderBook()
    b.on_signal("a")
    b.apply_feedback(fb(("a", "skipped")))
    assert b.on_close("a", "stop") is False


def test_daily_card_limit():
    b = TraderBook(max_sent=3)
    for s in "abc":
        assert b.on_signal(s) == "send"
    assert b.on_signal("d") == "daily limit of cards reached"


def test_feedback_applied_once_in_order():
    b = TraderBook()
    b.on_signal("a")
    recs = fb(("a", "took"))
    b.apply_feedback(recs)
    b.apply_feedback(recs)                                # same file re-read: nothing new
    recs += fb(("a", "exited"))
    assert b.apply_feedback(recs) == [("a", "exited")]


def test_daily_limit_counts_only_taken_trades():
    """2026-12-09 (user): the daily 8 counts trades he TOOK; skipped / untapped cards don't use it up."""
    b = TraderBook(max_taken=2)
    for s in "abcde":                                     # five cards, no taps: none counts
        assert b.on_signal(s) == "send"
    b.apply_feedback(fb(("e", "took")))
    b.on_close("e", "stop")
    assert b.on_signal("f") == "send"
    b.apply_feedback(fb(("f", "took"), ("f", "exited")))  # took then exited still counts as taken
    assert b.taken() == 2
    assert "daily limit" in b.on_signal("g")
