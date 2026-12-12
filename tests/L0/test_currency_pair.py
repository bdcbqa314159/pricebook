"""`CurrencyPair` — FX1's L0 piece (tranche 109).

Purified from the stock, which held it as content and not structure (§5): the identity reasoning
below is the stock's own, re-derived here rather than imported, and the stock's neighbours (a
settlement module, a conventions registry) are deliberately left behind until a product pulls them.

The one thing worth an oracle at this size is the **identity**, because getting it wrong is silent:
a pair that carried its settlement lag as a field would make `CurrencyPair(USD, JPY)` and the same
pair-with-a-lag two different dict keys, so a curve or a spot stored under one would be invisible to
a lookup by the other. The stock records that as its audit-3.6 finding and it holds here unchanged —
the lag is a *convention looked up by* the pair, never part of what the pair *is*.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from pricebook.foundation.money import Currency, CurrencyPair

USD = Currency("USD")
JPY = Currency("JPY", minor_units=0)
EUR = Currency("EUR")


def test_the_pair_is_its_two_CURRENCIES_and_nothing_else():
    """The identity, which is the whole content of the type.

    Value equality and hashing by the two currencies alone is what lets a pair key a quote store.
    Asserted both ways — equal pairs are one key, and a different quote is a different key — because
    only the second half catches an identity that collapses too far.
    """
    assert CurrencyPair(USD, JPY) == CurrencyPair(Currency("USD"), Currency("JPY", minor_units=0))
    assert hash(CurrencyPair(USD, JPY)) == hash(CurrencyPair(USD, JPY))

    # one dict key, not two — the property a quote store depends on
    store = {CurrencyPair(USD, JPY): 1}
    store[CurrencyPair(Currency("USD"), Currency("JPY", minor_units=0))] = 2
    assert len(store) == 1 and store[CurrencyPair(USD, JPY)] == 2

    # and the ORDER is part of the identity: USDJPY is not JPYUSD
    assert CurrencyPair(USD, JPY) != CurrencyPair(JPY, USD)
    assert len({CurrencyPair(USD, JPY), CurrencyPair(JPY, USD)}) == 2


def test_the_NAME_is_the_market_convention_base_then_quote():
    """`USDJPY` reads base-then-quote, as a desk writes it — so a log line is recognisable."""
    assert CurrencyPair(USD, JPY).name == "USDJPY"
    assert CurrencyPair(EUR, USD).name == "EURUSD"
    # the name is derived, never stored: a stored name could disagree with the currencies
    assert CurrencyPair(EUR, USD).name == f"{EUR.code}{USD.code}"


def test_a_pair_of_one_currency_WITH_ITSELF_is_REFUSED():
    """`USDUSD` is not a pair, and a spot of 1.0 for it is a number where a refusal belongs.

    Not in the stock's version, and added here because the FX engine divides by the two currencies'
    discount factors: a self-pair would silently give `F = S` for every maturity and read as a
    correctly-priced forward. Cheaper to refuse the input than to explain the output.
    """
    with pytest.raises(ValueError, match="a currency pair needs two different currencies"):
        CurrencyPair(USD, USD)
    # and equality of CODE is what matters, not object identity
    with pytest.raises(ValueError, match="two different currencies"):
        CurrencyPair(USD, Currency("USD"))


def test_the_pair_is_FROZEN_so_a_stored_quote_cannot_be_re_keyed_underneath_its_store():
    """A mutable key is a key that can stop matching its own entry (§3.3, and the reason for frozen).

    Assigned through a deliberately loose alias rather than a `type: ignore` — the charter forbids
    suppressions (§7) and the `debt` gate counts them (§8, which caught the first draft of this
    line). The looseness is the point: pyright's static refusal is exercised in CI, while what a
    runtime test can show is that bypassing it still fails loudly.
    """
    pair = CurrencyPair(USD, JPY)
    mutable: Any = pair
    with pytest.raises(FrozenInstanceError):
        mutable.base = EUR


def test_the_INVERSE_is_the_pair_read_the_other_way_which_the_symmetry_oracle_needs():
    """FX1's signature oracle values a call on `base/quote` against a put on `quote/base`, so the
    inversion is vocabulary the oracle needs rather than a convenience added speculatively (§6)."""
    assert CurrencyPair(USD, JPY).inverse == CurrencyPair(JPY, USD)
    assert CurrencyPair(USD, JPY).inverse.inverse == CurrencyPair(USD, JPY)
    assert CurrencyPair(USD, JPY).inverse.name == "JPYUSD"
