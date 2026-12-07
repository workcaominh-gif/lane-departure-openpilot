"""Lane departure decision (edge/ldw/departure.py): pure logic, no model, no network."""

from __future__ import annotations

import math

from edge.alerts import LdwEvent
from edge.ldw.departure import DepartureDetector, LaneFrame, LdwConfig

FPS = 10


def drive(offsets, speed=80.0, width=3.6, conf=0.9, indicator=None, cfg=None, **frame_kw):
    """offsets: car offset from the lane centre per frame (+ right). Returns the decisions."""
    det = DepartureDetector(cfg)
    out = []
    for i, off in enumerate(offsets):
        t = i / FPS
        f = LaneFrame(t, width / 2 + off, width / 2 - off, conf, **frame_kw)
        out.append(det.update(f, speed, indicator))
    return out


def ramp(start, v, seconds, hold=0.0):
    n = int(seconds * FPS)
    xs = [start + v * i / FPS for i in range(n)]
    return xs + [xs[-1]] * int(hold * FPS)


def onsets(decisions):
    return [(d.t, d.warning) for d in decisions if d.onset]


def test_slow_drift_right_warns_once_before_the_line():
    ds = drive([0.0] * 10 + ramp(0.0, 0.3, 4))
    on = onsets(ds)
    assert len(on) == 1 and on[0][1] == "right"
    d = next(d for d in ds if d.onset)
    # wheel 0.9 m from centre, lane half-width 1.8: margin at onset is inside the earliest warning line
    assert 0 < d.margin_m["right"] <= 0.75
    assert d.tlc_s["right"] is not None and d.tlc_s["right"] <= 1.0
    assert isinstance(d.event, LdwEvent) and d.event.side == "right" and d.event.indicator_unknown
    assert d.event.offset_m > 0


def test_drift_left_is_left():
    ds = drive([0.0] * 10 + ramp(0.0, -0.3, 4))
    assert [s for _, s in onsets(ds)] == ["left"]


def test_centred_driving_with_jitter_is_silent():
    xs = [0.05 * math.sin(i / 3) for i in range(600)]
    assert onsets(drive(xs)) == []


def test_minimum_speed_and_unknown_speed():
    xs = [0.0] * 10 + ramp(0.0, 0.3, 4)
    assert onsets(drive(xs, speed=40)) == []
    assert onsets(drive(xs, speed=None)) == []
    assert onsets(drive(xs, speed=None, cfg=LdwConfig(require_speed=False))) != []
    sup = [d.suppressed.get("right") for d in drive(xs, speed=40)]
    assert "speed" in sup


def test_low_confidence_and_unmarked_side_suppress():
    xs = [0.0] * 10 + ramp(0.0, 0.3, 4)
    assert onsets(drive(xs, conf=0.3)) == []
    ds = drive(xs, right_marked=False)
    assert onsets(ds) == [] and any(d.suppressed.get("right") == "unmarked" for d in ds)
    # the other side being unmarked does not matter
    assert onsets(drive(xs, left_marked=False)) != []


def test_indicator_toward_the_side_suppresses():
    xs = [0.0] * 10 + ramp(0.0, 0.3, 4)
    assert onsets(drive(xs, indicator="right")) == []
    assert onsets(drive(xs, indicator="left")) != []
    d = next(d for d in drive(xs, indicator="off") if d.onset)
    assert not d.event.indicator_unknown and not d.event.indicator_on


def test_fast_move_over_dashed_line_is_a_lane_change_but_solid_line_warns():
    xs = [0.0] * 10 + ramp(0.0, 1.0, 2.5)
    ds = drive(xs, right_dashed=True)
    assert onsets(ds) == [] and any(d.suppressed.get("right") == "lane_change" for d in ds)
    assert onsets(drive(xs)) == []  # unknown line type: treated like dashed
    assert [s for _, s in onsets(drive(xs, right_dashed=False))] == ["right"]


def test_hysteresis_no_second_warning_while_riding_the_line():
    # drift to the line, wobble on it for 5 s, come back, drift again
    wobble = [0.85 + 0.08 * math.sin(i) for i in range(50)]
    xs = [0.0] * 10 + ramp(0.0, 0.3, 3) + wobble + ramp(0.85, -0.3, 3, hold=2) + ramp(0.0, 0.3, 3.5)
    on = onsets(drive(xs))
    assert [s for _, s in on] == ["right", "right"]
    assert on[1][0] - on[0][0] > 8


def test_warning_ends_when_moving_back():
    xs = [0.0] * 10 + ramp(0.0, 0.3, 3) + ramp(0.9, -0.3, 3)
    ds = drive(xs)
    first = next(i for i, d in enumerate(ds) if d.onset)
    after = [d.warning for d in ds[first + 5 :]]
    assert after[-1] is None


def test_lane_switch_jump_resets_and_is_counted():
    det = DepartureDetector()
    w = 3.6
    for i in range(30):
        off = 0.3 * i / FPS + (0.0 if i < 20 else -w)  # tracker re-associates at frame 20
        d = det.update(LaneFrame(i / FPS, w / 2 + off, w / 2 - off, 0.9), 80)
    assert det.lane_switches == 1
    assert d.offset_m < 0


def test_bad_width_and_missing_lane_are_quiet():
    det = DepartureDetector()
    assert det.update(LaneFrame(0, 4.0, 4.0, 0.9), 80).suppressed == {"both": "bad_width"}
    assert det.update(LaneFrame(0.1, None, 1.8, 0.9), 80).suppressed == {"both": "no_lane"}


def test_from_centre_fit_matches_distances():
    f = LaneFrame.from_centre_fit(0, c0=0.4, width=3.6, confidence=1)
    # lane centre 0.4 m to our right: we sit left of centre, nearer the left line
    assert math.isclose(f.left_m, 1.4) and math.isclose(f.right_m, 2.2)
    d = DepartureDetector().update(f, 80)
    assert math.isclose(d.offset_m, -0.4)
