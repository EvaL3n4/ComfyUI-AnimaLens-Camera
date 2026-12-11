"""animalens-camera — the graded ISP node.

``isp.py`` renders; ``grade.py`` measures. This file is the seam: it renders a
cheap proxy, solves the ISP parameters that own a broken metric, applies the
solution to the full-resolution frame, and hands back the render plus a text
report.

Cost model. Solving never touches the output resolution: the proxy is
``grade_size`` when set, otherwise the frame's own short side clamped between
``SOLVE_PROXY_MIN`` and ``SOLVE_PROXY_MAX`` -- clamped from above only, since
upscaling a 32px input to 384px would grade invented pixels. Ten proxy renders
per broken metric (state measure, far probe, eight bisection steps), so a frame
with four broken metrics costs ~40 proxy renders -- a couple of seconds at 768px
on CPU. The final frame is rendered once, at full resolution.
"""

from __future__ import annotations

import json

import torch
import torch.nn.functional as F

import grade
import isp

# The solver's proxy render is never larger than this, even when the node's
# output is 12MP. It is also never smaller than ~384px: below that the frame-
# relative metrics (contrast, saturation) stop being comparable.
SOLVE_PROXY_MAX = 768
SOLVE_PROXY_MIN = 384


def _bands_widget_default() -> str:
    return json.dumps({"bands": grade.BANDS_DEFAULT}, indent=1)


class CameraIspGraded(isp.CameraIsp):
    """Camera ISP plus a candid-photo grade, optionally solved for."""

    CATEGORY = "animalens/camera"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    OUTPUT_TOOLTIPS = (
        "The rendered frame. Identical to Camera ISP when auto_grade is off.",
        "Per-metric band report: value, band, sub-score, and what the solver did.",
    )
    DESCRIPTION = (
        "Camera ISP with a candid-photo band report. Scores the render with "
        "lora-eval's rubric, and with auto_grade on, bisects the ISP parameters "
        "that own each broken metric back into its band."
    )

    @classmethod
    def INPUT_TYPES(cls):
        types = super().INPUT_TYPES()
        types["required"].update(
            {
                "bands_json": (
                    "STRING",
                    {
                        "default": _bands_widget_default(),
                        "multiline": True,
                        "tooltip": "Band block from `grade.py --calibrate <photos> "
                        "--size <N>`. Edges are [good_lo, good_hi, soft_lo, soft_hi] "
                        "and must be measured at this node's grade_size.",
                    },
                ),
                "auto_grade": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Solve the ISP parameters that own each broken "
                        "metric. Sensor and optics are never touched -- grain and "
                        "depth-of-field are reported, not tuned.",
                    },
                ),
                "grade_size": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 4096,
                        "step": 32,
                        "tooltip": "Short side to grade at. 0 = grade the actual "
                        "output and solve on a 768px proxy. Set it to whatever "
                        "`calibrate --size` used if the bands came from downsampled "
                        "photos; grain and local_contrast are scale-sensitive.",
                    },
                ),
            }
        )
        return types

    def apply(
        self,
        image,
        profile,
        mode,
        iso,
        exposure_ev,
        aperture,
        focus,
        style,
        render_mp,
        strength,
        seed,
        depth_map=None,
        bands_json=None,
        auto_grade=False,
        grade_size=0,
    ):
        def ungraded(message):
            """Render normally and explain why there is no grade.

            Every early exit goes through here: a broken band block or a missing
            evaluator must cost the report, never the image.
            """
            out = isp.render(
                image,
                profile=profile,
                mode=mode,
                iso=iso,
                exposure_ev=exposure_ev,
                aperture=aperture,
                focus=focus,
                style=style,
                seed=seed,
                strength=strength,
                depth_map=depth_map,
                render_mp=render_mp,
            )
            return (out, f"Camera ISP grade -- DISABLED\n{message}")

        try:
            bands, notes = grade.normalise_bands(grade.load_bands(bands_json))
        except (ValueError, TypeError, OverflowError, json.JSONDecodeError) as exc:
            return ungraded(f"band configuration rejected: {exc}")

        module = grade.evaluator_module()
        if module is None:
            return ungraded(
                "candid_evaluator is not importable; the render is ungraded."
            )
        missing = [
            name
            for name in ("_score_metrics", "_merge_config")
            if getattr(module, name, None) is None
        ]
        if missing:
            # An older or edited evaluator: measuring may work, pricing does
            # not. Say so rather than raising out of the node.
            return ungraded(
                f"candid_evaluator has no {', '.join(missing)}; the render is ungraded."
            )

        src = image
        if src.shape[-1] == 4:
            src = src[..., :3]
        short_side = min(int(src.shape[1]), int(src.shape[2]))

        # --- solve ---------------------------------------------------------
        overrides = {}
        solve_log = []
        used_proxy = 0
        if auto_grade:
            used_proxy = int(grade_size) or max(
                SOLVE_PROXY_MIN, min(short_side, SOLVE_PROXY_MAX)
            )
            used_proxy = min(used_proxy, short_side) or short_side

            def measure_at(params):
                rgb = self._proxy(
                    src,
                    profile,
                    mode,
                    iso,
                    exposure_ev,
                    aperture,
                    focus,
                    style,
                    seed,
                    used_proxy,
                    params,
                    depth_map,
                    strength,
                )
                return module.measure(rgb)

            base = isp.resolve_isp(profile, style)
            solved, solve_log, _ = grade.solve(
                measure_at,
                bands,
                base,
                min_skin=_skin_threshold(module),
            )
            overrides = {
                key: value
                for key, value in solved.items()
                if _resolve_float(base.get(key)) != _resolve_float(value)
            }
            solve_log.insert(0, f"proxy short side {used_proxy}px")

        # --- final render --------------------------------------------------
        out = isp.render(
            image,
            profile=profile,
            mode=mode,
            iso=iso,
            exposure_ev=exposure_ev,
            aperture=aperture,
            focus=focus,
            style=style,
            seed=seed,
            strength=strength,
            depth_map=depth_map,
            render_mp=render_mp,
            isp_overrides=overrides or None,
        )

        # --- grade ---------------------------------------------------------
        if grade_size:
            rgb = self._proxy(
                src,
                profile,
                mode,
                iso,
                exposure_ev,
                aperture,
                focus,
                style,
                seed,
                int(grade_size),
                overrides,
                depth_map,
                strength,
            )
            scale = f"{int(grade_size)}px proxy"
        else:
            rgb = out[0].detach().to("cpu", dtype=torch.float32).numpy()
            scale = f"native {int(rgb.shape[1])}x{int(rgb.shape[0])}"

        score, subs, metrics, skin = grade.grade_image(module, rgb, bands, 0)
        report = grade.build_report(
            score,
            subs,
            metrics,
            bands,
            skin,
            {
                "mode": "band",
                "scale": scale,
                "notes": notes,
                "solve_log": solve_log,
            },
        )
        if grade_size and grade_size < 768:
            report += (
                f"\nnote: grading at {int(grade_size)}px; grain and "
                "local_contrast read low at small sizes -- calibrate at this size."
            )
        return (out, report)

    def _proxy(
        self,
        src,
        profile,
        mode,
        iso,
        exposure_ev,
        aperture,
        focus,
        style,
        seed,
        size,
        params,
        depth_map,
        strength=1.0,
    ):
        """Render ``src`` at a short side of ``size`` for measurement.

        The *input* is downsampled, not the output, so the pipeline's grain,
        sharpening radius and 8x8 codec blocks all land at the proxy's pixel
        grid -- the same thing ``render_mp`` does in reverse. A downsampled
        output would average the grain away and score every frame clean.

        ``strength`` is passed through: grading a full-strength render of an
        image the node will deliver at 60% strength would describe pixels the
        user never sees.
        """
        h, w = int(src.shape[1]), int(src.shape[2])
        small = src
        if size and min(h, w) > size:
            scale = size / float(min(h, w))
            nh, nw = max(16, int(round(h * scale))), max(16, int(round(w * scale)))
            small = F.interpolate(
                src.permute(0, 3, 1, 2),
                size=(nh, nw),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).permute(0, 2, 3, 1)
            small = torch.clamp(small, 0.0, 1.0)

        depth = depth_map
        if depth is not None and (
            depth.shape[1] != small.shape[1] or depth.shape[2] != small.shape[2]
        ):
            depth = F.interpolate(
                depth.permute(0, 3, 1, 2),
                size=(int(small.shape[1]), int(small.shape[2])),
                mode="bilinear",
                align_corners=False,
            ).permute(0, 2, 3, 1)

        out = isp.render(
            small,
            profile=profile,
            mode=mode,
            iso=iso,
            exposure_ev=exposure_ev,
            aperture=aperture,
            focus=focus,
            style=style,
            seed=seed,
            strength=float(strength),
            depth_map=depth,
            render_mp=0.0,
            isp_overrides=params,
        )
        return out[0].detach().to("cpu", dtype=torch.float32).numpy()


def _resolve_float(value):
    """Compare ISP parameters without tripping over ints, str or missing keys."""
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _skin_threshold(module):
    """The evaluator's own skin gate, coerced defensively.

    The node must not care whether the constant exists, is None, or is a string:
    a malformed constant degrades to the evaluator's documented default rather
    than raising out of a render.
    """
    try:
        return float(getattr(module, "SKIN_MIN_FRACTION", 0.005))
    except (TypeError, ValueError, OverflowError):
        return 0.005


NODE_CLASS_MAPPINGS = {"AnimalensCameraIspGraded": CameraIspGraded}
NODE_DISPLAY_NAME_MAPPINGS = {"AnimalensCameraIspGraded": "Camera ISP (graded)"}
