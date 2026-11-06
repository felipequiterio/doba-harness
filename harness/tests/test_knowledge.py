"""Formula cards: BM25 search, dependency hop, de-duplication, model selection."""

from __future__ import annotations

import json

from harness.knowledge import (CardLibrary, catalogue, equation_key, output_symbol, output_unit,
                               select_cards, select_schema)
from harness.model import Reply, ScriptedModel
from harness.trace import Trace


def card(name, equation, variables=None, when=""):
    return {"name": name, "equation": equation, "variables": variables or {}, "when": when}


HOHMANN = card("hohmann-total-dv", "delta_v_total = (v_t1 - v_c1) + (v_c2 - v_t2)",
               {"v_c1": "circular speed at r_1 [m/s]", "v_t1": "transfer-ellipse speed at r_1 [m/s]"},
               "Sum of the magnitudes of the two impulsive Hohmann burns.")
CIRCULAR = card("circular-orbit-speed", "v = sqrt(mu / r)",
                {"v": "circular orbital speed [m/s]", "mu": "GM of the primary [m^3/s^2]",
                 "r": "orbital radius [m]"}, "two-body orbit, circular case.")
VIS_VIVA = card("vis-viva", "v = sqrt(mu * (2/r - 1/a))",
                {"v": "speed at radius r [m/s]", "a": "semi-major axis [m]"},
                "Two-body Keplerian orbit, any point on the orbit.")
ENERGY = card("orbital-speed-from-energy", "v = sqrt(mu*(2/r - 1/a))",
              {"v": "speed [m/s]"}, "The vis-viva relation.")
PERIOD = card("kepler-third-law", "T = 2*pi*sqrt(a^3 / mu)",
              {"T": "orbital period [s]", "a": "semi-major axis [m]"},
              "Period of a circular orbit; speed of the circular period.")
TSIOLKOVSKY = card("tsiolkovsky", "delta_v = Isp * g0 * ln(m0 / mf)",
                   {"delta_v": "delta-v [m/s]", "m0": "initial mass [kg]"}, "Rocket equation.")
LIB = [HOHMANN, CIRCULAR, VIS_VIVA, PERIOD, TSIOLKOVSKY]
TASK = "Compute the total delta-v of a Hohmann transfer from 400 km to 800 km."


def test_output_symbol_and_unit():
    assert output_symbol(CIRCULAR) == "v" and output_unit(CIRCULAR) == "m/s"
    assert output_symbol(card("e", "tan(E/2) = x  ⇒  E = 2 * atan(x)")) == "E"
    assert output_symbol(card("c", "cos(i) = y")) == "i"
    assert output_unit(HOHMANN) is None                  # output not described


def test_same_equation_is_kept_once_and_the_other_name_is_an_alias():
    lib = CardLibrary([ENERGY, VIS_VIVA, CIRCULAR])
    assert len(lib) == 2 and equation_key(ENERGY) == equation_key(VIS_VIVA)
    assert lib.aliases == {"orbital-speed-from-energy": ["vis-viva"]}
    assert lib.by_name["vis-viva"] is ENERGY
    assert "orbital-speed-from-energy (also: vis-viva)" in catalogue(lib.cards, aliases=lib.aliases)


def test_search_ranks_by_bm25_and_breaks_ties_by_name():
    lib = CardLibrary(LIB)
    assert lib.search(TASK, 1) == [HOHMANN]
    assert [c["name"] for c in lib.search("zzz", 2)] == sorted(c["name"] for c in LIB)[:2]


def test_producer_matches_on_what_a_card_computes_and_its_unit():
    lib = CardLibrary(LIB)
    assert lib.producer("v_c1", "circular speed at r_1 [m/s]") is CIRCULAR
    # "circular" also appears in kepler-third-law, whose output is in s: filtered out.
    assert lib.producer("T", "circular period [s]") is PERIOD
    assert lib.producer("x", "nothing matches") is None


def test_retrieve_hops_from_a_seed_to_the_cards_computing_its_inputs():
    lib = CardLibrary(LIB)
    got = [c["name"] for c in lib.retrieve(TASK, 3, seeds=1)]
    assert got[0] == "hohmann-total-dv" and "circular-orbit-speed" in got
    assert len(got) == 3


def test_retrieve_fills_up_to_k_and_never_repeats():
    lib = CardLibrary(LIB)
    got = [c["name"] for c in lib.retrieve(TASK, 5)]
    assert len(got) == len(set(got)) == 5


def test_select_schema_enumerates_names():
    s = select_schema(["a", "b"])
    assert s["properties"]["cards"]["items"]["enum"] == ["a", "b"]


def test_select_cards_keeps_the_models_order_caps_at_k_and_traces():
    lib = CardLibrary(LIB)
    m = ScriptedModel([json.dumps({"cards": ["vis-viva", "hohmann-total-dv", "vis-viva",
                                             "circular-orbit-speed"]})])
    tr = Trace()
    sel = select_cards(m, TASK, lib, k=2, trace=tr)
    assert [c["name"] for c in sel.cards] == ["vis-viva", "hohmann-total-dv"]
    assert not sel.fallback and sel.error is None
    assert [c.role for c in tr.calls] == ["select"]
    fmt = m.calls[0]["format"]
    assert "tsiolkovsky" in fmt["properties"]["cards"]["items"]["enum"]
    assert "FORMULA LIBRARY" in m.calls[0]["messages"][1]["content"]


def test_select_accepts_an_alias():
    lib = CardLibrary([ENERGY, VIS_VIVA, HOHMANN])
    m = ScriptedModel(['{"cards": ["vis-viva"]}'])
    sel = select_cards(m, TASK, lib, k=3)
    assert sel.cards == [ENERGY]
    assert "vis-viva" in m.calls[0]["format"]["properties"]["cards"]["items"]["enum"]


def test_select_falls_back_to_retrieve_on_bad_or_empty_replies():
    lib = CardLibrary(LIB)
    for reply in ["not json", '{"cards": []}', '{"cards": ["unknown"]}']:
        sel = select_cards(ScriptedModel([reply]), TASK, lib, k=2)
        assert sel.fallback and sel.cards == lib.retrieve(TASK, 2)
    sel = select_cards(ScriptedModel([Reply(content='{"cards": ["hoh', done_reason="length")]),
                       TASK, lib, k=2)
    assert sel.fallback and "cut off" in sel.error


def test_select_falls_back_on_a_model_error():
    def boom(messages, kw):
        raise ConnectionError("down")
    sel = select_cards(ScriptedModel([boom]), TASK, CardLibrary(LIB), k=2)
    assert sel.fallback and "down" in sel.error and len(sel.cards) == 2


def test_select_shortlists_a_big_library_with_retrieve():
    lib = CardLibrary(LIB)
    m = ScriptedModel(['{"cards": ["hohmann-total-dv"]}'])
    sel = select_cards(m, TASK, lib, k=2, shortlist=3)
    assert sel.shortlist == [c["name"] for c in lib.retrieve(TASK, 3)]
    assert m.calls[0]["format"]["properties"]["cards"]["items"]["enum"] == sel.shortlist


def test_select_with_expand_adds_the_dependencies_of_the_pick():
    lib = CardLibrary(LIB)
    sel = select_cards(ScriptedModel(['{"cards": ["hohmann-total-dv"]}']), TASK, lib, k=3, expand=True)
    assert sel.cards[0] is HOHMANN and "circular-orbit-speed" in sel.added
    assert [c["name"] for c in sel.cards] == ["hohmann-total-dv"] + sel.added
    plain = select_cards(ScriptedModel(['{"cards": ["hohmann-total-dv"]}']), TASK, lib, k=3)
    assert plain.cards == [HOHMANN] and plain.added == []
