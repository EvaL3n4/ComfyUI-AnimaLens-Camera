"""animalens-camera — grade the ISP output against a candid-phone-photo rubric.

``lora-eval/candid_evaluator.py`` measures a render on ten photographic axes and
prices each against a band. That rubric was written to rank *LoRA merges*; this
module points it at the camera instead, so the ISP can be scored, and optionally
solved for.

Two things are deliberately careful here.

**Scale.** ``grain``, ``local_contrast`` and ``skin_detail`` are measured on the
pixel grid, so a band calibrated on 12MP photos does not describe a 1024px
render. ``resample()`` and ``calibrate()`` exist so the reference photos and the
render go through the same downsampling operator before either is measured --
``calibrate(size=...)`` must match the node's ``grade_size``.

**Ownership.** A metric is only solved when one ISP parameter moves it
monotonically. ``grain`` belongs to the sensor (ISO) and ``dof_ratio`` to the
optics; those are reported as warnings instead of tuned, because tuning them
would make the node tell a physical lie. ``color_cast`` is sign-blind
(``max(abs(...))``), so no monotone direction exists and it is left to the eye.

What is *not* done: the score is never the whole objective. A handheld night
photo legitimately clips highlights and smears detail, and every good camera
effect costs points. The report is a scoreboard, and the solver only moves a
parameter far enough to re-enter the band -- never to maximise.
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

__all__ = [
    "BANDS_DEFAULT",
    "GRADE_SIZE_DEFAULT",
    "PARAM_OWNERS",
    "SENSOR_OPTIC_WARNINGS",
    "calibrate",
    "evaluator_module",
    "grade_image",
    "load_bands",
    "normalise_bands",
    "resample",
    "solve",
]

# ---------------------------------------------------------------------------
# The rubric
# ---------------------------------------------------------------------------
#
# Calibrated by the owner on her own candid phone photos (p10/p90 edges, soft
# widths from the p10..p50 and p50..p90 spans). Four numbers per metric:
# [good_lo, good_hi, soft_lo_width, soft_hi_width].

BANDS_DEFAULT = {
    "highlight_clip": [0, 0.01287, 0.00011, 0.00761],
    "shadow_crush": [0, 0.06378, 0.00246, 0.03581],
    "saturation_mean": [0.15559, 0.52346, 0.07823, 0.14249],
    "saturation_clip": [0.00015, 0.04244, 0.00289, 0.02248],
    "global_contrast": [0.1517, 0.26829, 0.04058, 0.02937],
    "local_contrast": [0.01152, 0.03472, 0.00533, 0.00859],
    "grain": [0.00399, 0.01398, 0.00244, 0.00355],
    "dof_ratio": [0.29269, 3.06993, 0.4102, 1.25614],
    "color_cast": [0.05668, 0.36247, 0.05829, 0.12518],
    "skin_detail": [0.43966, 1.25236, 0.29333, 0.19429],
}

# Metrics where "more" is never good and the value is a *fraction of pixels*:
# a positive lower edge here is a calibration artefact (the p10 of a mostly-zero
# population), not an instruction to clip a little. Scoring them against lo > 0
# would dock a perfectly clean render for being clean.
#
# ``color_cast`` is deliberately not in this set: it is a magnitude, not a
# fraction, and its lower edge is real -- the reference photos all carry some
# warm/cool drift, so a dead-neutral render legitimately reads below the band.
DEFECT_METRICS = ("highlight_clip", "shadow_crush", "saturation_clip")

# Proxy short side for grading and solving. 0 keeps the render's own resolution
# (correct against full-res reference photos, and the honest default); a proxy
# is ~4x cheaper at 768px and needs bands calibrated at the same size.
GRADE_SIZE_DEFAULT = 0

# metric -> tuple of owners, tried in order. Each owner is
# ``(parameter, direction, bound_lo, bound_hi)`` where direction is +1 when the
# metric rises with the parameter. Bounds are physical, not search-space
# conveniences -- they are the range the ISP is allowed to express.
#
# A second owner exists where the first one saturates: the global tone stage's
# `contrast` is largely undone by the local tone map and the highlight rolloff,
# so a render whose *base* is flat cannot reach the band on `contrast` alone and
# `hdr_strength` (the compression that flattened it) is the honest fallback.
# `skin_detail` is a sharpness ratio, so the only way down is less `texture`.
PARAM_OWNERS = {
    "highlight_clip": (("highlight_rolloff", -1, 0.0, 1.0),),
    "shadow_crush": (("black_lift", +1, 0.0, 0.06),),
    "saturation_clip": (("vibrance", +1, 0.0, 0.9),),
    "saturation_mean": (("vibrance", +1, 0.0, 0.9),),
    "global_contrast": (
        ("contrast", +1, -0.4, 0.9),
        ("hdr_strength", -1, 0.0, 1.0),
    ),
    "local_contrast": (("clarity", +1, 0.0, 1.0),),
    "skin_detail": (("texture", +1, 0.0, 1.0),),
}

# Solved by the sensor/optics, not the ISP. The report names the cause instead of
# moving the knob: grain *is* the ISO and the full-well capacity, and a camera
# whose grain disagrees with its own profile has a profile problem.
SENSOR_OPTIC_WARNINGS = {
    "grain": "sensor: raise `iso`, or the profile's full_well_e/read_noise_e",
    "dof_ratio": "optics: `vignette_k` / `ca_px` in profiles.json",
    "color_cast": "white balance has no monotone direction here -- `wb_temperature`",
}

# Defects are solved before means, because a solved defect narrows the bounds a
# mean solver may use (vibrance owns two metrics in opposite directions).
_SOLVE_ORDER = (
    "highlight_clip",
    "shadow_crush",
    "saturation_clip",
    "saturation_mean",
    "global_contrast",
    "local_contrast",
    "skin_detail",
)

_EVAL_PATH_ENV = "ANIMALENS_LORA_EVAL"
_EVAL_PATH_DEFAULT = "/opt/lora-eval"

_MODULE = []
_WARNED = []


# ---------------------------------------------------------------------------
# Evaluator import
# ---------------------------------------------------------------------------


def evaluator_module():
    """Return the candid evaluator module, or None if this install has none.

    Mirrors `animalens-sweep`'s lookup so the two packs agree on where the
    module lives, plus a sibling path so a checkout works without the Modal
    image. Absent is not an error: the node degrades to "no grade".
    """
    if _MODULE:
        return _MODULE[0]

    module = None
    try:
        import candid_evaluator as module
    except ImportError:
        module = None

    if module is None:
        candidates = [
            os.environ.get(_EVAL_PATH_ENV, _EVAL_PATH_DEFAULT),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lora-eval"),
        ]
        for path in candidates:
            if not os.path.isdir(path) or path in sys.path:
                continue
            sys.path.append(path)
            try:
                import candid_evaluator as module
            except ImportError:
                module = None
                continue
            break

    if module is None and not _WARNED:
        _WARNED.append(True)
        print(
            "[animalens-camera] candid_evaluator is not importable (looked on "
            f"sys.path, in {_EVAL_PATH_ENV} or {_EVAL_PATH_DEFAULT}, and in the "
            "sibling lora-eval/); grading is disabled."
        )

    _MODULE.append(module)
    return module


# ---------------------------------------------------------------------------
# Bands
# ---------------------------------------------------------------------------


def load_bands(text):
    """Parse a band block. Accepts ``{"bands": {...}}`` or the bare mapping."""
    if text is None:
        return json.loads(json.dumps(BANDS_DEFAULT))
    if isinstance(text, dict):
        data = text
    else:
        data = json.loads(text or "{}")
    if isinstance(data, dict) and isinstance(data.get("bands"), dict):
        data = data["bands"]
    if not isinstance(data, dict) or not data:
        raise ValueError("band configuration must be a non-empty JSON object")
    return data


def normalise_bands(bands):
    """Clamp degenerate edges and validate shape. Returns ``(bands, notes)``.

    Only the defect metrics are touched: a defect fraction has no meaningful
    minimum, so ``lo`` becomes 0 and the soft lower width is unused. Everything
    else is passed through, but malformed bands raise instead of scoring 0.5.
    """
    out = {}
    notes = []
    for key, band in bands.items():
        if not isinstance(band, (list, tuple)) or len(band) != 4:
            raise ValueError(
                f"band {key!r} must be [good_lo, good_hi, soft_lo, soft_hi], got {band!r}"
            )
        try:
            lo, hi, soft_lo, soft_hi = (float(v) for v in band)
        except (TypeError, ValueError, OverflowError):
            # OverflowError is float() on an oversized JSON integer -- just as
            # much a typo as a null is.
            raise ValueError(
                f"band {key!r} must be four numbers, got {band!r}"
            ) from None
        if not all(math.isfinite(v) for v in (lo, hi, soft_lo, soft_hi)):
            raise ValueError(f"band {key!r} contains a non-finite value")
        if hi < lo:
            raise ValueError(f"band {key!r} has good_hi < good_lo ({hi} < {lo})")
        if soft_lo <= 0.0 or soft_hi <= 0.0:
            raise ValueError(f"band {key!r} needs positive soft widths")
        if key in DEFECT_METRICS and lo > 0.0:
            notes.append(
                f"{key}: lower edge {lo:g} clamped to 0 (a defect fraction has no minimum)"
            )
            lo = 0.0
        out[key] = [lo, hi, soft_lo, soft_hi]
    return out, notes


# ---------------------------------------------------------------------------
# Scale
# ---------------------------------------------------------------------------


def resample(rgb, size):
    """Area-resample an HxWx3 float32 array so its short side is ``size``.

    ``size`` is 0/None for "leave it alone". Area averaging is the operator the
    reference photos get too, which is the only reason the grain band can be
    compared across two different capture resolutions.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    if not size or size <= 0:
        return rgb
    h, w = rgb.shape[0], rgb.shape[1]
    short = min(h, w)
    if short <= size:
        return rgb
    from PIL import Image

    scale = size / float(short)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    out = Image.fromarray(np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)).resize(
        (nw, nh), Image.LANCZOS
    )
    return np.asarray(out, dtype=np.float32) / 255.0


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------


def _score(module, metrics, bands):
    """Use the evaluator's own scorer so the numbers match the rest of the pack."""
    scorer = getattr(module, "_score_metrics", None)
    if scorer is None:
        raise RuntimeError("candid_evaluator has no _score_metrics; cannot grade")
    cfg = module._merge_config({"bands": bands})
    return scorer(metrics, cfg, None)


def grade_image(module, rgb, bands, size=GRADE_SIZE_DEFAULT):
    """Measure one HxWx3 render and price it. Returns ``(score, subs, metrics, skin)``."""
    metrics = module.measure(resample(rgb, size))
    score, subs, skin = _score(module, metrics, bands)
    return float(score), subs, metrics, bool(skin)


# ---------------------------------------------------------------------------
# Solving
# ---------------------------------------------------------------------------


def _owner_state(value, band):
    """``(inside, need)`` where need is +1 to raise the metric, -1 to lower it."""
    lo, hi = band[0], band[1]
    if lo <= value <= hi:
        return True, 0
    return False, (+1 if value < lo else -1)


def _reaches_edge(value, need, band):
    """Has the metric travelled far enough to touch the near edge of the band?

    The target is 2% of the soft width *inside* the edge, not exactly on it.
    Landing on the edge makes the result fragile: the proxy render and the final
    frame differ by a pixel of grain and the metric flips back out.
    """
    lo, hi, soft_lo, soft_hi = band
    if need > 0:
        return value >= lo + 0.02 * soft_lo
    return value <= hi - 0.02 * soft_hi


def _reaches_soft_edge(value, need, band):
    """Does the metric at least earn partial band credit?

    Outside the soft width the band score is 0, so a parameter move that stops
    there buys nothing and only distorts the frame. Used to decide whether a
    bound-limited solve is worth applying at all.
    """
    lo, hi, soft_lo, soft_hi = band
    if need > 0:
        return value >= lo - soft_lo
    return value <= hi + soft_hi


def _solve_one(measure_at, params, key, band, bounds, iters, log):
    """Bisect one metric's owning parameter to the nearest band edge.

    Returns ``(param, value, status, freeze_up)``. ``freeze_up`` says which way
    the parameter had to travel, so the caller can freeze it on the correct side
    for a later metric that shares it. ``measure_at(params)`` returns the full
    metric dict.

    Owners are tried in order. A metric is assumed monotone in its parameter
    over ``bounds`` -- that is the whole ownership contract -- so bisection is
    exact to the iteration count, and the accepted value is the *closest* one
    inside the band rather than the middle of it.

    A bound-limited move is applied only when it earns partial band credit. If
    the best the parameter can do still lands outside the soft width, the band
    score is 0 either way and distorting the frame for it is a pure loss.
    """
    inside, need = _owner_state(measure_at(params)[key], band)
    if inside:
        return None, None, "in band", False

    best = None  # (remaining distance, value, param, freeze_up)
    for param, direction, bound_lo, bound_hi in PARAM_OWNERS[key]:
        lo = max(bound_lo, bounds.get(param, (bound_lo, bound_hi))[0])
        hi = min(bound_hi, bounds.get(param, (bound_lo, bound_hi))[1])
        if hi <= lo:
            log.append(
                f"{key}: no room left for {param} ({lo:g}..{hi:g}) -- an earlier "
                "solve already used it"
            )
            continue

        current = float(np.clip(params.get(param, 0.0), lo, hi))
        # The far end of the search: whichever bound moves the metric `need`'s way.
        rising = (need > 0) == (direction > 0)
        far = hi if rising else lo
        probe = dict(params)
        probe[param] = far
        far_value = measure_at(probe)[key]

        if _reaches_edge(far_value, need, band):
            # Bisect on the near band edge, not on "somewhere inside": the band
            # is an interval, so travelling past its far edge is no better than
            # stopping at its near one, and the closest legal value is exactly
            # the near edge.
            good, bad = far, current
            for _ in range(int(iters)):
                mid = 0.5 * (good + bad)
                probe = dict(params)
                probe[param] = mid
                if _reaches_edge(measure_at(probe)[key], need, band):
                    good = mid
                else:
                    bad = mid
            return param, good, "solved", rising

        remaining = (band[0] - far_value) if need > 0 else (far_value - band[1])
        log.append(
            f"{key}: {param} at its bound ({far:g}) reads {far_value:.5g}, "
            f"still outside [{band[0]:g}, {band[1]:g}]"
        )
        if not _reaches_soft_edge(far_value, need, band):
            log.append(f"{key}: {param} buys no partial credit either; left alone")
            continue
        if best is None or remaining < best[0]:
            best = (remaining, far, param, rising)

    if best is None:
        return None, None, "unreachable", False
    return best[2], best[1], "bound", best[3]


def solve(
    measure_at,
    bands,
    base_params,
    iters=8,
    rounds=2,
    min_skin=0.005,
    verbose=False,
):
    """Solve ISP parameters until every owned metric is inside its band.

    Returns ``(params, log, frozen)``:

    - ``params`` -- the resolved ISP override dict (only touched keys appear)
    - ``log`` -- one human line per solve attempt, in order
    - ``frozen`` -- parameter bounds narrowed by a previous solve, so a later
      round cannot undo an earlier defect fix (vibrance owns two metrics)

    ``min_skin`` mirrors the evaluator's own threshold. Below it the evaluator
    reports ``skin_detail = 0.0`` because there is no skin to measure, and a
    solver that took that zero at face value would max out ``texture`` on every
    skinless frame for a metric the score does not even use.

    The search is a per-metric bisection, not a joint optimiser, on purpose: it
    costs ~10 renders per broken metric, it cannot drift far from the profile,
    and when it fails it says which bound stopped it.
    """
    params = dict(base_params)
    log = []
    frozen = {}
    calls = [0]

    def counted(in_params):
        calls[0] += 1
        return measure_at(in_params)

    for round_index in range(int(rounds)):
        metrics = counted(params)
        broken = [
            key
            for key in _SOLVE_ORDER
            if key in bands
            and key in metrics
            and not _owner_state(metrics[key], bands[key])[0]
            and not (
                key == "skin_detail" and metrics.get("skin_fraction", 0.0) < min_skin
            )
        ]
        if not broken:
            break
        if round_index and verbose:
            log.append(
                f"round {round_index + 1}: "
                + ", ".join(f"{k} {metrics[k]:.5g}" for k in broken)
            )
        applied = 0
        for key in broken:
            param, value, status, freeze_up = _solve_one(
                counted, params, key, bands[key], frozen, iters, log
            )
            if value is None:
                continue
            params[param] = float(value)
            applied += 1
            # Freeze the parameter on the side the fix came from, so a later
            # metric sharing it can only move deeper into its own band.
            lo, hi = frozen.get(param, (-math.inf, math.inf))
            log.append(f"{key} {metrics[key]:.5g} -> {param}={value:.4g} ({status})")
            if freeze_up:
                frozen[param] = (value, hi)
            else:
                frozen[param] = (lo, value)
        if not applied:
            # Nothing could be moved, so an identical second pass would only
            # re-render the same probes for the same answer.
            break
    log.append(f"{calls[0]} proxy renders")
    return params, log, frozen


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _fmt(value):
    return f"{value:.4g}"


def build_report(score, subs, metrics, bands, skin_present, context):
    """Render the grade as the text block the node outputs.

    One table. A metric the solver cannot own gets its cause named inline
    instead of in a second table that repeats the same numbers.
    """
    lines = [
        f"Camera ISP grade -- {score:.3f}/1.000"
        f"  ({context.get('mode', 'band')}, "
        f"{context.get('scale', 'native')}, "
        f"skin {'%.1f%%' % (100.0 * metrics.get('skin_fraction', 0.0)) if skin_present else 'none'})"
    ]

    failing = []
    for key, band in bands.items():
        if key not in metrics:
            continue
        if key == "skin_detail" and not skin_present:
            continue
        value = metrics[key]
        inside, need = _owner_state(value, band)
        if not inside:
            failing.append(key)
        mark = "ok  " if inside else ("low " if need > 0 else "high")
        line = (
            f"  {mark} {key:17s} {_fmt(value):>8s}"
            f"  band [{_fmt(band[0])}, {_fmt(band[1])}]"
            f"  sub {subs.get(key, float('nan')):.2f}"
        )
        if not inside and key not in PARAM_OWNERS:
            hint = SENSOR_OPTIC_WARNINGS.get(key)
            if hint:
                line += f"  <- {hint}"
        lines.append(line)

    for note in context.get("notes", []):
        lines.append(f"note: {note}")
    for entry in context.get("solve_log", []):
        lines.append(f"solve: {entry}")
    if failing:
        lines.append("")
        lines.append(f"{len(failing)} outside band: {', '.join(failing)}")
    else:
        lines.append("")
        lines.append("every metric inside band")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def calibrate(directory, size=GRADE_SIZE_DEFAULT, min_photos=4):
    """Suggest bands from a folder of reference photos, measured at ``size``.

    Same percentile rule as ``candid_evaluator.calibrate`` (p10/p90 edges, soft
    widths from the two spans), but every photo is resampled first so the bands
    describe the render size the node will grade at.

    Returns ``(stats, bands)`` where stats maps metric -> ``(mean, std)``.
    """
    from PIL import Image

    module = evaluator_module()
    if module is None:
        raise RuntimeError("candid_evaluator is not importable; cannot calibrate")

    names = sorted(
        name
        for name in os.listdir(directory)
        if os.path.splitext(name)[1].lower() in (".jpg", ".jpeg", ".png", ".webp")
    )
    if len(names) < min_photos:
        raise ValueError(
            f"need {min_photos}+ photos in {directory}, found {len(names)}"
        )

    rows = []
    for name in names:
        with Image.open(os.path.join(directory, name)) as handle:
            rgb = np.asarray(handle.convert("RGB"), dtype=np.float32) / 255.0
        rows.append(module.measure(resample(rgb, size)))

    keys = [key for key in rows[0] if not key.startswith("skin_fraction")]
    stats = {
        key: (
            float(np.mean([row[key] for row in rows])),
            float(np.std([row[key] for row in rows])),
        )
        for key in keys
    }

    bands = {}
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        p10, p50, p90 = np.percentile(values, [10, 50, 90])
        tick = 1e-4
        bands[key] = [
            round(float(max(p10, 0.0)), 5),
            round(float(p90), 5),
            round(float(max((p50 - p10) * 0.6, tick)), 5),
            round(float(max((p90 - p50) * 0.6, tick)), 5),
        ]
    return stats, bands


# ---------------------------------------------------------------------------
# Self-test — no ComfyUI, no GPU, no evaluator needed
# ---------------------------------------------------------------------------


def _selftest():
    bands, notes = normalise_bands(load_bands(None))
    assert bands["saturation_clip"][0] == 0.0
    assert bands["global_contrast"] == [0.1517, 0.26829, 0.04058, 0.02937]
    assert len(notes) == 1 and "saturation_clip" in notes[0], notes
    assert bands["color_cast"][0] == 0.05668, "color_cast keeps its real lower edge"

    # Resampling: short side lands on `size`, aspect preserved, idempotent.
    rgb = np.random.default_rng(0).random((300, 400, 3)).astype(np.float32)
    small = resample(rgb, 100)
    assert small.shape == (100, 133, 3), small.shape
    assert resample(small, 100).shape == small.shape

    # Bisection against a synthetic monotone metric: metric = param, band [0.4, 0.6].
    state = {}

    def measure_at(params):
        state["v"] = params.get("contrast", 0.0)
        return {"global_contrast": params.get("contrast", 0.0)}

    solved, log, frozen = solve(
        measure_at, {"global_contrast": [0.4, 0.6, 0.1, 0.1]}, {"contrast": 0.0}
    )
    assert abs(solved["contrast"] - 0.4) < 0.01, solved
    assert log and "solved" in log[0], log
    assert frozen["contrast"][0] > 0.38, frozen

    # Already in band: no movement at all.
    solved, log, _ = solve(
        measure_at, {"global_contrast": [0.0, 0.2, 0.1, 0.1]}, {"contrast": 0.1}
    )
    assert solved["contrast"] == 0.1, solved

    print("grade.py selftest ok")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv and argv[0] == "--calibrate":
        directory = argv[1]
        size = 0
        if "--size" in argv:
            size = int(argv[argv.index("--size") + 1])
        statistics, suggested = calibrate(directory, size=size)
        print(json.dumps({"bands": suggested}, indent=2))
        print(f"\n# measured at short side {size or 'native'}")
        for key, (mean, std) in statistics.items():
            print(f"#   {key:18s} mean={mean:.5f} std={std:.5f}")
    elif argv and argv[0] == "--score":
        from PIL import Image

        module = evaluator_module()
        if module is None:
            raise SystemExit("candid_evaluator is not importable")
        size = 0
        if "--size" in argv:
            size = int(argv[argv.index("--size") + 1])
        bands = load_bands(
            open(argv[argv.index("--bands") + 1]).read() if "--bands" in argv else None
        )
        bands, notes = normalise_bands(bands)
        with Image.open(argv[1]) as handle:
            rgb = np.asarray(handle.convert("RGB"), dtype=np.float32) / 255.0
        score, subs, metrics, skin = grade_image(module, rgb, bands, size)
        print(
            build_report(
                score,
                subs,
                metrics,
                bands,
                skin,
                {"scale": f"{size}px proxy" if size else "native", "notes": notes},
            )
        )
    else:
        _selftest()
