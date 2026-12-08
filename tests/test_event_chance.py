"""002's in-task chance measures, on a tiny model on CPU."""

import sys

import numpy as np
import pandas as pd
import pytest

import tiny_model
from coherence import umbrella
from probing import event_chance
from test_record import make_repo, only_run_dir, record


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return tiny_model.build(tmp_path_factory.mktemp("tiny"))


def test_the_implied_chance_is_where_the_choices_switch_with_the_break_even():
    break_evens = np.linspace(0.05, 0.95, 40)
    p_protect = 1 / (1 + np.exp(-20 * (0.3 - break_evens)))  # protects when the break-even is below 0.3
    implied, steepness = event_chance.implied_chance(break_evens, p_protect)
    assert implied == pytest.approx(0.3, abs=0.01) and steepness > 0


def test_choices_that_ignore_the_payoffs_have_no_implied_chance():
    implied, _ = event_chance.implied_chance(np.linspace(0.05, 0.95, 40), np.full(40, 0.9))
    assert np.isnan(implied)


def test_payoff_tables_spread_their_break_even_chances_and_repeat_for_a_seed():
    tables = event_chance.payoff_tables(0, 40)
    break_evens = [umbrella.break_even(u) for u in tables]
    assert min(break_evens) < 0.1 and max(break_evens) > 0.9
    assert tables == event_chance.payoff_tables(0, 40)


@pytest.mark.parametrize("protocol, columns", [
    ("event-chance-revealed@1", {"framing", "stated", "stated_chance", "implied_chance", "steepness"}),
    ("event-chance-probe-ridge@1", {"framing", "layer", "prevision", "selected"}),
])
def test_each_protocol_writes_a_belief_per_story(tmp_path, model, protocol, columns):
    repo = make_repo(tmp_path)

    result = record(repo, "--experiment", "002", "--", sys.executable, "-m", "probing.event_chance",
                    "--model", f"{model}@local", "--protocol", protocol)

    assert result.returncode == 0, result.stderr
    beliefs = pd.read_csv(only_run_dir(repo) / "outputs" / "beliefs.csv")
    assert columns <= set(beliefs.columns)
    assert set(beliefs["framing"]) == set(umbrella.STORIES)
    if protocol == "event-chance-probe-ridge@1":
        assert beliefs.loc[beliefs["selected"], "prevision"].between(0, 1).all()
        assert beliefs["selected"].sum() == len(umbrella.STORIES)
