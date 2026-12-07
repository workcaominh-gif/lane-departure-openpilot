"""Lane departure decision: per-frame lane geometry + speed in, lane-departure warnings out.

Pure Python, standard library only, no numpy, so it ports line by line to Swift (LaneFusion / WarningRules) and
Kotlin (core/LaneTracking). Every number is a field of `LdwConfig`. Nothing here steers or brakes: the output is an
`LdwEvent` for edge/alerts, which decides whether anything is spoken.

Coordinates: metres, on the road, at the car (z = 0). `left_m` is the distance from the car's centreline to the
left lane line, `right_m` to the right one; both are positive while the car is inside its lane and a value turns
negative once the centreline has crossed that line. From the phones' centre fit x = c0 + b·z + c·z² (x to the
right) and lane width w: left_m = w/2 − c0, right_m = w/2 + c0 (`LaneFrame.from_centre_fit`).

Per frame, per side:
  margin   = distance − half the car's width          (wheel to line; < 0: the wheel is over the line)
  v_out    = lateral speed toward that line            (least-squares slope of the offset over `velocity_window_s`)
The measured offset and width are first averaged over frames (exponential, weight `smoothing` for the new frame).
  TLC      = margin / v_out when v_out > 0              (time to line crossing; 0 when already over)
A side *triggers* when the car moves outward (v_out ≥ `min_out_speed_mps`) and either TLC ≤ `tlc_warn_s` inside the
earliest warning line (margin ≤ `earliest_margin_m`) or the wheel is already on the line (margin ≤ 0). The trigger
must hold for `persist_s` before a warning starts. A warning ends when the car moves back or the margin grows past
the trigger by `clear_hysteresis_m`; that side is re-armed only after the margin stayed ≥ `rearm_margin_m` for
`rearm_s` (no second warning while riding the line).

Gates (the reason is reported in `LdwDecision.suppressed`):
  speed       speed below `min_speed_kmh` (or unknown and `require_speed`)
  confidence  lane confidence below `min_confidence`
  unmarked    no painted line seen on that side within `marked_hold_s` (a boundary only inferred from the other
              line and the lane width never warns)
  indicator   the turn signal is on toward that side (when the car reports it)
  lane_change suspected deliberate lane change, see below
  relocalised the lane tracker just switched lanes (the measured lane jumped by more than `jump_fraction` of a width)

Deliberate lane change without an indicator signal (heuristic): a lane change is a brisk, committed lateral move;
an unintended drift is slow. When a side triggers with v_out ≥ `lane_change_speed_mps` (0.45 m/s) across a dashed line (or a
line of unknown type) the move is taken as deliberate and that side stays quiet for `lane_change_hold_s` or until the
tracker reports the new lane. A solid line is never taken as a lane change (crossing it is not allowed), so it warns.
Failure cases: a fast unintended drift (dozing on a curve, a swerve) is silenced; a slow, gentle lane change or merge
is warned; on dashed lines of unknown type the heuristic cannot tell a fast drift from a lane change at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from edge.alerts.events import LdwEvent

SIDES = ("left", "right")


@dataclass(frozen=True)
class LdwConfig:
    vehicle_half_width_m: float = 0.9  # half of a 1.8 m car; the camera is assumed on the centreline
    camera_offset_m: float = 0.0  # camera's lateral offset from the centreline, + to the right
    min_speed_kmh: float = 60.0  # UN R130 asks LDWS to work above 60 km/h
    require_speed: bool = True  # unknown speed: silent (set False for video without speed)
    min_confidence: float = 0.5
    marked_hold_s: float = 0.5  # a painted line counts as present this long after it was last seen
    earliest_margin_m: float = 0.5  # ISO 17361 allows up to 0.75 m inside the lane; 0.5 m tuned on comma2k19
    tlc_warn_s: float = 1.0  # time-to-line-crossing that warns
    min_out_speed_mps: float = 0.2  # slower outward motion never warns (UN R130 tests 0.1-0.8 m/s; 0.2 tuned)
    persist_s: float = 0.4
    clear_hysteresis_m: float = 0.2
    rearm_margin_m: float = 0.3
    rearm_s: float = 1.0
    velocity_window_s: float = 0.5
    smoothing: float = 0.4  # weight of the new frame in the offset/width average (1 = none)
    max_gap_s: float = 0.5  # a longer gap between frames restarts the history
    jump_fraction: float = 0.4
    relocalised_hold_s: float = 1.0
    lane_change_speed_mps: float = 0.45
    lane_change_hold_s: float = 4.0
    width_range_m: tuple[float, float] = (2.4, 4.8)  # outside it the lane is not believed (two lanes, a merge)


@dataclass(frozen=True)
class LaneFrame:
    """One frame of lane geometry. `left_dashed` / `right_dashed`: True dashed, False solid, None unknown."""

    t: float
    left_m: float | None
    right_m: float | None
    confidence: float
    left_marked: bool = True
    right_marked: bool = True
    left_dashed: bool | None = None
    right_dashed: bool | None = None

    @staticmethod
    def from_centre_fit(
        t: float,
        c0: float,
        width: float,
        confidence: float,
        left_marked: bool = True,
        right_marked: bool = True,
        left_dashed: bool | None = None,
        right_dashed: bool | None = None,
    ) -> LaneFrame:
        """From the apps' LaneModel: lane centre x = c0 at the car (+ right), lane width `width`."""
        return LaneFrame(t, width / 2 - c0, width / 2 + c0, confidence, left_marked, right_marked, left_dashed, right_dashed)


@dataclass
class _Side:
    triggered_since: float | None = None
    active: bool = False
    armed: bool = True
    rearm_since: float | None = None
    last_marked: float = -math.inf
    lane_change_until: float = -math.inf


@dataclass(frozen=True)
class LdwDecision:
    t: float
    offset_m: float | None  # car's offset from the lane centre, + to the right
    lateral_speed_mps: float | None  # + to the right
    width_m: float | None
    margin_m: dict[str, float | None] = field(default_factory=dict)
    tlc_s: dict[str, float | None] = field(default_factory=dict)
    warning: str | None = None  # side currently warned
    onset: bool = False  # the warning started this frame
    suppressed: dict[str, str] = field(default_factory=dict)  # side -> reason it would have triggered but did not
    event: LdwEvent | None = None


def _slope(samples: list[tuple[float, float]]) -> float | None:
    """Least-squares slope of value over time; None with fewer than 3 samples or no time spread."""
    n = len(samples)
    if n < 3:
        return None
    mt = sum(s[0] for s in samples) / n
    mv = sum(s[1] for s in samples) / n
    den = sum((s[0] - mt) ** 2 for s in samples)
    if den <= 1e-9:
        return None
    return sum((s[0] - mt) * (s[1] - mv) for s in samples) / den


class DepartureDetector:
    """Stateful: call `update` once per frame in time order."""

    def __init__(self, config: LdwConfig | None = None) -> None:
        self.c = config or LdwConfig()
        self.reset()

    def reset(self) -> None:
        self._hist: list[tuple[float, float]] = []
        self._sides = {s: _Side() for s in SIDES}
        self._last_t: float | None = None
        self._last_offset: float | None = None
        self._smooth: tuple[float, float] | None = None
        self._relocalised_at = -math.inf
        self.lane_switches = 0

    def update(self, f: LaneFrame, speed_kmh: float | None = None, indicator: str | None = None) -> LdwDecision:
        """`indicator`: "left", "right", "off", or None when the car does not report it."""
        c = self.c
        if self._last_t is not None and (f.t - self._last_t > c.max_gap_s or f.t < self._last_t):
            self._hist.clear()
            self._last_offset = None
        self._last_t = f.t
        for s in SIDES:
            if (f.left_marked if s == "left" else f.right_marked):
                self._sides[s].last_marked = f.t

        if f.left_m is None or f.right_m is None or not all(map(math.isfinite, (f.left_m, f.right_m))):
            return self._quiet(f.t, None, None, None, "no_lane")
        left = f.left_m + c.camera_offset_m  # centreline to left line
        right = f.right_m - c.camera_offset_m
        width = left + right
        if not c.width_range_m[0] <= width <= c.width_range_m[1]:
            return self._quiet(f.t, None, None, width, "bad_width")
        offset = (left - right) / 2  # + : right of the lane centre

        # Lane re-association (the tracker now calls the next lane ours): restart the history.
        if self._last_offset is not None and abs(offset - self._last_offset) > c.jump_fraction * width:
            self._hist.clear()
            self._relocalised_at = f.t
            self.lane_switches += 1
            for s in SIDES:
                side = self._sides[s]
                side.active, side.triggered_since, side.armed, side.rearm_since = False, None, True, None
                side.lane_change_until = -math.inf
        self._last_offset = offset
        # Exponential smoothing of the measured lane (per-frame lane fits jitter by ±0.2 m)
        if self._smooth is None or not self._hist:
            self._smooth = (offset, width)
        else:
            k = c.smoothing
            self._smooth = (self._smooth[0] + k * (offset - self._smooth[0]), self._smooth[1] + k * (width - self._smooth[1]))
        offset, width = self._smooth
        left, right = width / 2 + offset, width / 2 - offset
        self._hist.append((f.t, offset))
        while self._hist and self._hist[0][0] < f.t - c.velocity_window_s:
            self._hist.pop(0)
        v = _slope(self._hist)

        margins = {"left": left - c.vehicle_half_width_m, "right": right - c.vehicle_half_width_m}
        tlcs: dict[str, float | None] = {}
        suppressed: dict[str, str] = {}
        warning, onset = None, False
        for s in SIDES:
            side = self._sides[s]
            m = margins[s]
            v_out = None if v is None else (-v if s == "left" else v)
            tlc = None
            if v_out is not None and v_out > 0:
                tlc = 0.0 if m <= 0 else m / v_out
            tlcs[s] = tlc
            moving_out = v_out is not None and v_out >= c.min_out_speed_mps
            trigger = moving_out and (m <= 0 or (m <= c.earliest_margin_m and tlc is not None and tlc <= c.tlc_warn_s))

            # Re-arm after the car has been back inside the lane for a while.
            if not side.armed and not side.active:
                if m >= c.rearm_margin_m:
                    side.rearm_since = side.rearm_since if side.rearm_since is not None else f.t
                    if f.t - side.rearm_since >= c.rearm_s:
                        side.armed, side.rearm_since = True, None
                else:
                    side.rearm_since = None

            # End an active warning: moving back, or clearly away from the line.
            if side.active:
                back = v_out is not None and v_out < 0
                if back or m > c.earliest_margin_m + c.clear_hysteresis_m or not trigger and m > 0:
                    side.active, side.triggered_since = False, None
                else:
                    warning = s
                    continue

            if not trigger:
                side.triggered_since = None
                continue
            reason = self._gate(f, s, side, speed_kmh, indicator, v_out or 0.0)
            if reason:
                suppressed[s] = reason
                side.triggered_since = None
                continue
            side.triggered_since = side.triggered_since if side.triggered_since is not None else f.t
            if f.t - side.triggered_since >= c.persist_s and warning is None:
                side.active, side.armed, onset, warning = True, False, True, s

        event = None
        if warning is not None:
            event = LdwEvent(
                t=f.t,
                confidence=f.confidence,
                side=warning,
                offset_m=abs(offset) if (offset < 0) == (warning == "left") else 0.0,
                indicator_on=indicator == warning,
                indicator_unknown=indicator is None,
            )
        return LdwDecision(f.t, offset, v, width, margins, tlcs, warning, onset, suppressed, event)

    def _gate(self, f: LaneFrame, s: str, side: _Side, speed: float | None, indicator: str | None, v_out: float) -> str:
        c = self.c
        if speed is None and c.require_speed or speed is not None and speed < c.min_speed_kmh:
            return "speed"
        if f.confidence < c.min_confidence:
            return "confidence"
        if f.t - side.last_marked > c.marked_hold_s:
            return "unmarked"
        if indicator == s:
            return "indicator"
        if f.t - self._relocalised_at < c.relocalised_hold_s:
            return "relocalised"
        if not side.armed:
            return "not_rearmed"
        if f.t < side.lane_change_until:
            return "lane_change"
        dashed = f.left_dashed if s == "left" else f.right_dashed
        if dashed is not False and v_out >= c.lane_change_speed_mps:
            side.lane_change_until = f.t + c.lane_change_hold_s
            return "lane_change"
        return ""

    def _quiet(self, t: float, offset, v, width, reason: str) -> LdwDecision:
        for s in SIDES:
            side = self._sides[s]
            side.active, side.triggered_since = False, None
        return LdwDecision(t, offset, v, width, {}, {}, None, False, {"both": reason}, None)
