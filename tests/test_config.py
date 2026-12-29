"""The settings of ROLM: which loops read, what every loop does, and which settings are refused."""
import pytest

from rolm.config import ROLM, Step


@pytest.mark.parametrize(
    ("loops", "reads"),
    [(4, (1, 2)), (8, (1, 2, 4)), (16, (1, 4, 8)), (32, (1, 8, 16)), (64, (1, 16, 32)), (10, (1, 3, 5))],
)
def test_default_read_schedule(loops, reads):
    assert ROLM().reads_for(loops) == reads


def test_plan_reads_once_and_routes_afterwards():
    plan = ROLM(reads=(1, 4)).plan(8)
    assert plan == (Step.READ, Step.ROUTE, Step.ROUTE, Step.READ, Step.ROUTE, Step.ROUTE, Step.ROUTE, Step.ROUTE)


def test_a_read_that_the_next_loop_repeats_is_exact_attention():
    plan = ROLM().plan(4)
    assert plan == (Step.EXACT, Step.READ, Step.ROUTE, Step.ROUTE)


def test_a_read_in_the_last_loop_is_exact_attention():
    assert ROLM(reads=(1, 3)).plan(3) == (Step.READ, Step.ROUTE, Step.EXACT)


def test_parse_takes_json_options():
    config = ROLM.parse({"chunks": 32, "top": 2, "reads": [1, 4]})
    assert config == ROLM(chunks=32, top=2, reads=(1, 4))


@pytest.mark.parametrize(
    "options",
    [
        {"chunks": 0},
        {"chunks": 3},
        {"top": 2, "chunks": 1},
        {"top": -1},
        {"window": -1},
        {"sinks": -1},
        {"reads": ()},
        {"reads": (2, 4)},
        {"reads": (1, 4, 2)},
        {"reads": (1, 2, 2)},
        {"no_such_setting": 1},
    ],
)
def test_wrong_settings_are_refused(options):
    with pytest.raises(ValueError):
        ROLM.parse(options)


def test_reads_beyond_the_loops_are_refused():
    with pytest.raises(ValueError):
        ROLM(reads=(1, 9)).plan(8)
