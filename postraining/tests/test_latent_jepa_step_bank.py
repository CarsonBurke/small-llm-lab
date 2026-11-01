import numpy as np
import pandas as pd

from postraining.latent_jepa.build_step_bank import build, is_table_holdout, steps_of
from postraining.latent_jepa.chain_ceiling import parse
from postraining.latent_jepa.text import Episodes, Ragged


def test_steps_follow_the_reduction_with_gold_earlier_results():
    assert steps_of(parse("-5 + (7 + 3 - (8 + -5))")) == [("7 + 3", "10", "+"), ("8 + -5", "3", "+"), ("10 - 3", "7", "-"), ("-5 + 7", "2", "+")]


def test_bank_drops_heldout_identities_and_the_table_holdout():
    frame = pd.DataFrame({"module": ["arithmetic__add_sub_multiple"] * 2, "split": ["train", "dev"],
                          "question": ["1 + 2 + 30 + 400", "1 + 2"], "answer": ["433", "3"]})
    bank, counts = build(frame)
    assert "1 + 2" not in set(bank["question"])
    assert counts["dropped_heldout"] == 1
    assert not any(is_table_holdout(q) for q in bank["question"])
    assert set(bank["module"]) == {"step__+"}


def test_concat_keeps_rows_addressable():
    a = Ragged.from_lists([[1, 2], [3]])
    b = Ragged.from_lists([[4], [5, 6, 7]])
    both = Ragged.concat(a, b)
    assert both.take([0, 3]).flat.tolist() == [1, 2, 5, 6, 7]
    assert len(both) == 4
    assert np.array_equal(both.lengths, [2, 1, 1, 3])


def test_ridge_read_finds_a_planted_linear_code_and_not_a_product_of_it():
    from postraining.latent_jepa.primitive_readout import ridge_read

    rng = np.random.default_rng(0)
    a, b = np.meshgrid(np.arange(-9, 10.0), np.arange(-9, 10.0))
    a, b = a.ravel(), b.ravel()
    x = np.stack([a, b], 1) @ rng.normal(size=(2, 64)) + .01 * rng.normal(size=(361, 64))
    fit = rng.random(361) > .2
    assert ridge_read(x, a + b, fit, rng)["rounded"] > .9
    assert ridge_read(x, a * b, fit, rng)["r2"] < .2
