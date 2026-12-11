"""animalens-camera — deterministic camera + ISP emulation.

Simulates the chain between a lens and a JPEG on disk, in the order a real
camera performs it::

    linearize -> white balance -> exposure -> global tone -> local tone map
    -> Oklab colour science -> depth of field -> vignette -> lateral CA
    -> display encode -> two-scale sharpening -> Bayer mosaic -> shot/read
    noise + PRNU -> bilinear demosaic -> ADC quantise -> JPEG (DCT + 4:2:0)

Every stage is a closed-form function of its input. All stochastic stages draw
from per-image CPU ``torch.Generator`` instances seeded from ``seed`` and the
batch index, so a given (image, params, seed) always yields identical pixels --
independent of device, process, batch composition, or what ran before it.

Physically the model is deliberately *not* an artistic filter set:
  * shot noise follows sigma = sqrt(signal) in photoelectrons, so it scales
    with ISO and lives in the shadows instead of sitting flat over the frame;
  * noise is injected on the Bayer mosaic, i.e. per photosite, which is why the
    residual speckle after demosaic is chroma-dominated exactly like a sensor;
  * vignetting is a cos-fourth falloff applied in linear light;
  * the codec stage is a real 8x8 DCT quantiser with 4:2:0 chroma subsampling,
    which is where the block structure and chroma bleeding come from.

The tanh-limited two-scale sharpening follows the approach in
MONKEYFOREVER2/ComfyUI-CameraForensicRealism (MIT), which is the cleanest
halo-suppressed formulation I found; everything else is written from first
principles against published sensor/ISP behaviour.
"""

from __future__ import annotations

import json
import math
import os

import torch
import torch.nn.functional as F

__all__ = [
    "CameraIsp",
    "PROFILES",
    "PROFILE_LABELS",
    "PHOTOGRAPHIC_STYLES",
    "render",
]

_PROFILE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "profiles.json"
)

# Reference pixel count the optics/sensor constants are expressed against.
_REF_MP = 12.19  # 4032 x 3024, the iPhone's native 12MP output
_REF_PIXELS = _REF_MP * 1_000_000.0

_LUMA = (0.2126, 0.7152, 0.0722)

# Recipe.8 Photographic Styles, as offsets on the ISP parameters.
PHOTOGRAPHIC_STYLES: dict[str, dict] = {
    "Standard": {},
    "Vibrant": {"vibrance": +0.22, "contrast": +0.08, "clarity": +0.06},
    "Rich Contrast": {"contrast": +0.26, "shadow_lift": -0.12, "highlights": +0.10},
    "Warm": {"wb_temperature": +0.18, "highlight_warmth": +0.10},
    "Cool": {"wb_temperature": -0.18, "shadow_tint": +0.10},
    "Natural": {"vibrance": -0.15, "contrast": -0.08, "texture": -0.10},
    "None": {"_raw": True},
}


def _load_profiles() -> dict:
    with open(_PROFILE_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)["profiles"]


PROFILES = _load_profiles()
PROFILE_LABELS = {k: v["label"] for k, v in PROFILES.items()}


# ---------------------------------------------------------------------------
# Transfer functions
# ---------------------------------------------------------------------------


def _srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(
        x <= 0.04045,
        x / 12.92,
        torch.clamp((x + 0.055) / 1.055, min=0.0).pow(2.4),
    )


def _linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, min=0.0)
    return torch.clamp(
        torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.pow(1.0 / 2.4) - 0.055),
        0.0,
        1.0,
    )


def _luma(x: torch.Tensor) -> torch.Tensor:
    """Rec.709 luminance of an (N,3,H,W) tensor -> (N,1,H,W)."""
    return x[:, 0:1] * _LUMA[0] + x[:, 1:2] * _LUMA[1] + x[:, 2:3] * _LUMA[2]


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# ---------------------------------------------------------------------------
# Blur primitives (separable, stride-1, replicate-padded)
# ---------------------------------------------------------------------------


def _box(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Centered box blur of an (N,C,H,W) tensor. Preserves shape exactly.

    A stride-1 box of kernel 2r+1 costs O(H*W*r), which is pathological at the
    radii this pipeline uses (the tone-map base layer wants r~150 at 12MP). For
    large radii we run the box on a decimated copy and upsample: the result is
    a low-pass filter either way, so the decimation removes no information the
    filter was going to keep. That makes cost O(H*W) in the radius.
    """
    if radius < 1:
        return x
    if radius > 8:
        ds = max(2, radius // 4)
        small = F.avg_pool2d(x, ds)
        small = _box(small, max(1, int(round(radius / ds))))
        return F.interpolate(
            small, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
    p = F.pad(x, (radius, radius, radius, radius), mode="replicate")
    return F.avg_pool2d(p, kernel_size=2 * radius + 1, stride=1)


def _smooth(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Two box passes ~ triangle filter: smoother falloff than a single box."""
    return _box(_box(x, radius), radius)


def _px(base_px: float, h: int, w: int) -> int:
    """Scale a constant expressed at the 12MP reference to the working size."""
    scale = math.sqrt((h * w) / _REF_PIXELS)
    return max(1, int(round(base_px * scale)))


# ---------------------------------------------------------------------------
# Oklab (linear sRGB <-> Oklab)
# ---------------------------------------------------------------------------

_LIN_TO_LMS = (
    (0.4122214708, 0.5363325363, 0.0514459929),
    (0.2119034982, 0.6806995451, 0.1073969566),
    (0.0883024619, 0.2817188376, 0.6299787005),
)
_LMS_TO_LAB = (
    (0.2104542553, 0.7936177850, -0.0040720468),
    (1.9779984951, -2.4285922050, 0.4505937099),
    (0.0259040371, 0.7827717662, -0.8086757660),
)
_LAB_TO_LMS = (
    (1.0, 0.3963377774, 0.2158037573),
    (1.0, -0.1055613458, -0.0638541728),
    (1.0, -0.0894841775, -1.2914855480),
)
_LMS_TO_LIN = (
    (4.0767416621, -3.3077115913, 0.2309699292),
    (-1.2684380046, 2.6097574011, -0.3413193965),
    (-0.0041960863, -0.7034186147, 1.7076147010),
)


def _mat3(rows, x: torch.Tensor) -> torch.Tensor:
    """Apply a 3x3 matrix to an (N,3,H,W) tensor."""
    return torch.stack(
        [
            rows[i][0] * x[:, 0] + rows[i][1] * x[:, 1] + rows[i][2] * x[:, 2]
            for i in range(3)
        ],
        dim=1,
    )


def _linear_to_oklab(x: torch.Tensor) -> torch.Tensor:
    lms = _mat3(_LIN_TO_LMS, x).clamp(min=0.0)
    lms = lms.pow(1.0 / 3.0)
    return _mat3(_LMS_TO_LAB, lms)


def _oklab_to_linear(lab: torch.Tensor) -> torch.Tensor:
    lms = _mat3(_LAB_TO_LMS, lab)
    return _mat3(_LMS_TO_LIN, lms * lms * lms)


# ---------------------------------------------------------------------------
# Deterministic noise
# ---------------------------------------------------------------------------


def _randn(n: int, h: int, w: int, seed: int, device, dtype) -> torch.Tensor:
    """Per-image i.i.d. N(0,1) on the CPU generator, stacked into (N,1,H,W).

    CPU generation trades a little speed for reproducibility: the same seed
    yields the same field on any device, unlike a CUDA generator.
    """
    planes = []
    for i in range(n):
        g = torch.Generator(device="cpu")
        g.manual_seed((seed + 0x9E3779B97F4A7C15 * (i + 1)) & 0x7FFFFFFFFFFFFFFF)
        planes.append(torch.randn(1, 1, h, w, generator=g, dtype=torch.float32))
    return torch.cat(planes, dim=0).to(device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# Optics
# ---------------------------------------------------------------------------


def _radial_r2(h: int, w: int, device, dtype) -> torch.Tensor:
    """Squared normalised radius, corner == 1.0, shape (1,1,H,W)."""
    yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, 1, 1, w)
    return (xx * xx + yy * yy) / 2.0


def _vignette(x: torch.Tensor, k: float) -> torch.Tensor:
    """Cos-fourth illumination falloff, applied in linear light."""
    if k <= 0.0:
        return x
    _, _, h, w = x.shape
    r2 = _radial_r2(h, w, x.device, x.dtype)
    return x / (1.0 + k * r2) ** 2


def _lateral_ca(x: torch.Tensor, ca_px: float) -> torch.Tensor:
    """Scale R outward and B inward with radius, in pixel units at this size."""
    if ca_px <= 0.0:
        return x
    n, _, h, w = x.shape
    # Convert a corner displacement in pixels to a normalised radial factor.
    ca = (ca_px * math.sqrt((h * w) / _REF_PIXELS)) * 2.0 / max(h, w)
    if ca <= 0.0:
        return x
    yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w)
    gx = xx.expand(n, h, w)
    gy = yy.expand(n, h, w)

    out = []
    for ch, factor in ((0, 1.0 - ca), (2, 1.0 + ca)):
        # Shrink the sampling grid to displace that channel outward.
        grid = torch.stack((gx * factor, gy * factor), dim=-1)
        sampled = F.grid_sample(
            x[:, ch : ch + 1],
            grid,
            mode="bicubic",
            padding_mode="border",
            align_corners=False,
        )
        out.append(sampled)
    return torch.cat([out[0], x[:, 1:2], out[1]], dim=1)


def _lens_distortion(x: torch.Tensor, k1: float) -> torch.Tensor:
    """Radial distortion, Brown's first term, in linear light.

    ``k1`` is dimensionless and lives in the same normalised space as
    ``_radial_r2`` (corner r^2 = 1), so it is a property of the lens and not of
    the render size. Negative is pincushion -- the corner magnification every
    profile here carries -- positive is barrel.

    The renderer needs the inverse of the usual forward map: for each output
    pixel we ask which source radius put it there. ``r_d = r_u(1 + k1 r_u^2)``
    is fixed-point iterated for ``r_u``; it converges in three passes for the
    magnitudes a real lens has, and there is nothing to solve at all when the
    frame is small enough that the displacement is sub-pixel.
    """
    if k1 == 0.0:
        return x
    n, _, h, w = x.shape
    yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w)
    gx = xx.expand(n, h, w)
    gy = yy.expand(n, h, w)

    rd = torch.sqrt((gx * gx + gy * gy) / 2.0)
    ru = rd
    for _ in range(3):
        ru = rd / (1.0 + k1 * ru * ru).clamp(min=0.2)
    factor = torch.where(rd > 1e-6, ru / rd.clamp(min=1e-6), torch.ones_like(rd))

    grid = torch.stack((gx * factor, gy * factor), dim=-1)
    return F.grid_sample(
        x, grid, mode="bicubic", padding_mode="border", align_corners=False
    )


def _disc_kernel(radius: int, device, dtype) -> torch.Tensor:
    r = int(radius)
    yy, xx = torch.meshgrid(
        torch.arange(-r, r + 1, device=device, dtype=dtype),
        torch.arange(-r, r + 1, device=device, dtype=dtype),
        indexing="ij",
    )
    disc = ((xx * xx + yy * yy) <= r * r).to(dtype)
    disc = disc / disc.sum()
    return disc.view(1, 1, 2 * r + 1, 2 * r + 1).expand(3, 1, 2 * r + 1, 2 * r + 1)


def _depth_of_field(
    linear: torch.Tensor,
    depth: torch.Tensor,
    aperture_f: float,
    focus: float,
    floor: float = 1.2,
) -> torch.Tensor:
    """Disc-convolution bokeh weighted by defocus distance.

    ``depth`` is (N,1,H,W) with 0 = near, 1 = far. Blur is applied in linear
    light so speculars bloom instead of averaging to grey.

    ``floor`` is the widest aperture the formula is allowed to assume. Photo
    mode keeps the physical floor of f/1.2; portrait mode lowers it because its
    ``aperture`` is iOS's *simulated* f-stop, not a real lens (see ``render``).
    """
    _, _, h, w = linear.shape
    # Thin-lens intuition: blur radius ~ 1/f-number, expressed in px @12MP.
    # f/1.78 -> 17px, f/8 -> 4px, f/11 -> 2px. That is the actual subject
    # separation a 24mm-equivalent lens gives at those apertures.
    #
    # Deliberately *not* scaled by focal length: on a phone the telephoto has a
    # smaller sensor and a larger f-number, so its depth of field is roughly
    # twice as wide as the main camera's. The creamy look people call "iPhone
    # portrait" exists only because Apple synthesises it.
    base = 0.5 * 60.0 / max(aperture_f, floor)
    radius = max(1, min(int(round(base * math.sqrt((h * w) / _REF_PIXELS))), 41))

    if focus <= 0.0:
        # Auto-focus on the nearest quarter of the central 60% of the frame.
        h0, h1 = int(h * 0.2), int(h * 0.8)
        w0, w1 = int(w * 0.2), int(w * 0.8)
        roi = depth[:, :, h0:h1, w0:w1][:, :, ::4, ::4].flatten(1)
        focus_t = torch.quantile(roi, 0.10, dim=1).view(-1, 1, 1, 1)
    else:
        focus_t = torch.as_tensor(focus, device=linear.device, dtype=linear.dtype)

    dist = (depth - focus_t).abs()
    mask = _smoothstep((dist - 0.12) / 0.30)

    kernel = _disc_kernel(radius, linear.device, linear.dtype)
    blurred = F.conv2d(linear, kernel, padding=radius, groups=3)
    return torch.lerp(linear, blurred, mask.expand_as(linear))


def _lens_flare(linear: torch.Tensor, amount: float, threshold: float) -> torch.Tensor:
    """Veiling glare: light that strikes the front element and scatters.

    The physical story the model tells is the one that matters downstream: the
    brightest parts of the scene are lifted out, spread over a broad kernel,
    and added back over *everything*. That is why a real lens with a window in
    frame raises its black floor, desaturates the shadows and clips highlights
    it never received direct light from -- all three are things the grader
    sees as ``highlight_clip`` and ``color_cast`` moving.

    Scatter is built at three scales rather than as one disc. Aerial haze, the
    coating's micro-scatter and internal reflections between elements all
    coexist, and a single radius reads as a hard-edged halo instead of a
    falloff.
    """
    if amount <= 0.0:
        return linear
    thr = min(max(threshold, 0.0), 0.95)
    excess = torch.clamp((_luma(linear) - thr) / (1.0 - thr), 0.0, 1.0)
    energy = linear * excess

    _, _, h, w = linear.shape
    short = min(h, w)
    scales = (
        (max(1, short // 16), 1.0),
        (max(2, short // 4), 0.70),
        (max(3, short), 0.55),
    )
    glow = torch.zeros_like(linear)
    total = 0.0
    for radius, weight in scales:
        glow = glow + weight * _smooth(energy, radius)
        total += weight
    glow = glow / total

    tint = torch.tensor((1.0, 0.97, 0.92), device=linear.device, dtype=linear.dtype)
    return linear + amount * glow * tint.view(1, 3, 1, 1)


def _motion_blur(x: torch.Tensor, px: float, angle_deg: float) -> torch.Tensor:
    """Shutter integration along a straight line.

    ``px`` is a path length at the 12MP reference, so a half-pixel handheld
    smear at capture resolution is invisible in a 1024px preview -- which is
    correct: it is below the sampling limit there. Uniform taps are used
    because a mechanical shutter averages the scene uniformly across the
    exposure; the sub-pixel weights fall out of the bilinear sampling rather
    than from a kernel.
    """
    if px <= 0.0:
        return x
    n, _, h, w = x.shape
    length = px * math.sqrt((h * w) / _REF_PIXELS)
    if length < 0.25:
        return x

    taps = max(3, min(33, (int(math.ceil(length)) * 2) | 1))
    th = math.radians(angle_deg)
    # One pixel is 2/w (or 2/h) wide in grid_sample's normalised frame.
    step_x = math.cos(th) * length * 2.0 / w
    step_y = math.sin(th) * length * 2.0 / h

    base_y = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
    base_x = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
    base_x = base_x.view(1, 1, w).expand(n, h, w)
    base_y = base_y.view(1, h, 1).expand(n, h, w)

    acc = torch.zeros_like(x)
    for t in torch.linspace(-0.5, 0.5, taps, device=x.device, dtype=x.dtype):
        grid = torch.stack(
            (
                base_x + float(t) * step_x,
                base_y + float(t) * step_y,
            ),
            dim=-1,
        )
        acc = acc + F.grid_sample(
            x, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
    return acc / taps


# ---------------------------------------------------------------------------
# Tone
# ---------------------------------------------------------------------------


def _global_tone(
    linear: torch.Tensor,
    exposure: float,
    contrast: float,
    shadow_lift: float,
    highlight_rolloff: float,
) -> torch.Tensor:
    x = linear * (2.0**exposure)

    if shadow_lift > 0.0:
        y = _luma(x)
        gain = 1.0 + 0.9 * shadow_lift * torch.exp(-y / 0.08)
        x = x * gain

    if contrast != 0.0:
        c = 1.0 + 0.55 * contrast
        x = 0.18 * torch.clamp(x, min=0.0).div(0.18).pow(c)

    if highlight_rolloff > 0.0:
        knee = 1.0 - 0.55 * highlight_rolloff
        excess = torch.clamp(x - knee, min=0.0)
        span = max(1e-6, 1.0 - knee)
        t = excess / span
        x = torch.where(x > knee, knee + span * (t / (1.0 + t)), x)

    return x


def _local_tone_map(linear: torch.Tensor, strength: float) -> torch.Tensor:
    """Durand-style base/detail separation on log2 luminance.

    Compresses the low-frequency base layer around its own mean (local shadows
    up, local highlights down) while passing detail through untouched. This is
    the stage that produces the "everything is evenly exposed but still crisp"
    look Smart HDR has.
    """
    if strength <= 0.0:
        return linear
    _, _, h, w = linear.shape
    y = torch.clamp(_luma(linear), min=1e-6)
    log_y = torch.log2(y)

    _TONE_RADIUS = 0.05 * 3024.0  # 5% of the 12MP short side
    radius = max(2, _px(_TONE_RADIUS, h, w))
    base = _smooth(log_y, radius)
    detail = log_y - base

    mean = base.flatten(1).mean(dim=1).view(-1, 1, 1, 1)
    compression = 1.0 - 0.45 * strength
    new_log = mean + (base - mean) * compression + detail

    ratio = torch.exp2(new_log) / y
    ratio = torch.clamp(ratio, 0.35, 2.8)
    return linear * ratio


# ---------------------------------------------------------------------------
# Colour science
# ---------------------------------------------------------------------------


def _color_science(
    linear: torch.Tensor,
    vibrance: float,
    skin_protection: float,
    shadow_tint: float,
    highlight_warmth: float,
) -> torch.Tensor:
    """Hue-preserving vibrance with a real skin mask, plus Apple's split tone."""
    if vibrance <= 0.0 and shadow_tint <= 0.0 and highlight_warmth <= 0.0:
        return linear

    lab = _linear_to_oklab(torch.clamp(linear, min=0.0))
    L, a, b = lab[:, 0:1], lab[:, 1:2], lab[:, 2:3]

    if vibrance > 0.0:
        chroma = torch.hypot(a, b)
        hue = torch.atan2(b, a) * (180.0 / math.pi)

        # Skin: hue near 50 deg, plausible chroma, plausible lightness.
        hue_w = torch.exp(-0.5 * ((hue - 50.0) / 18.0) ** 2)
        chroma_w = torch.clamp(chroma / 0.03, 0.0, 1.0) * torch.clamp(
            (0.22 - chroma) / 0.08, 0.0, 1.0
        )
        light_w = torch.clamp((L - 0.20) / 0.15, 0.0, 1.0) * torch.clamp(
            (0.95 - L) / 0.15, 0.0, 1.0
        )
        skin = torch.clamp(hue_w * chroma_w * light_w, 0.0, 1.0)

        sat = 1.0 + vibrance * 0.55 * torch.clamp(1.0 - chroma / 0.22, 0.0, 1.0)
        sat_eff = sat - (sat - 1.0) * skin * skin_protection * 0.85
        new_chroma = chroma * sat_eff

        # Soft-cap skin chroma so faces never go orange.
        capped = torch.minimum(
            new_chroma, 0.145 + 0.6 * (new_chroma - 0.145).clamp(min=0.0)
        )
        scale = capped / torch.clamp(chroma, min=1e-6)
        a = a * scale
        b = b * scale

    if shadow_tint > 0.0 or highlight_warmth > 0.0:
        # Cool shadows (toward blue, -b), warm highlights (toward yellow, +b).
        sh_w = torch.clamp(1.0 - L / 0.35, 0.0, 1.0)
        hi_w = torch.clamp((L - 0.55) / 0.45, 0.0, 1.0)
        b = b + (highlight_warmth * hi_w - shadow_tint * sh_w) * 0.035
        a = a + (highlight_warmth * hi_w - shadow_tint * sh_w) * 0.010

    return torch.clamp(_oklab_to_linear(torch.cat([L, a, b], dim=1)), min=0.0)


# ---------------------------------------------------------------------------
# Sharpening (display-referred, luminance only)
# ---------------------------------------------------------------------------


def _sharpen(srgb: torch.Tensor, texture: float, clarity: float) -> torch.Tensor:
    """Two-scale luma unsharp mask with tanh soft-limiting.

    Plain unsharp masking produces bright halos because the overshoot is
    unbounded. tanh saturates the correction, so edges stay crisp while the
    halo amplitude is capped -- which is much closer to what a good ISP does.
    """
    if texture <= 0.0 and clarity <= 0.0:
        return srgb
    _, _, h, w = srgb.shape
    y = _luma(srgb)

    r_fine = max(1, _px(3.4, h, w))  # 12MP native: ~3px USM radius
    r_mid = max(3, int(min(h, w) * 0.02))  # 2% of the short side, frame-relative

    fine_base = _box(y, r_fine)
    fine = y - fine_base
    mid = fine_base - _smooth(y, r_mid)

    limit = 0.18
    new_y = (
        y
        + texture * 1.3 * limit * torch.tanh(fine / limit)
        + clarity * 0.9 * limit * torch.tanh(mid / limit)
    )
    scale = torch.clamp(new_y / torch.clamp(y, min=1e-4), 0.4, 2.5)
    return torch.clamp(srgb * scale, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Sensor
# ---------------------------------------------------------------------------


def _bayer_masks(h: int, w: int, device, dtype) -> torch.Tensor:
    """(3,H,W) RGGB photosite masks."""
    m = torch.zeros(3, h, w, device=device, dtype=dtype)
    m[0, 0::2, 0::2] = 1.0
    m[1, 0::2, 1::2] = 1.0
    m[1, 1::2, 0::2] = 1.0
    m[2, 1::2, 1::2] = 1.0
    return m


_DEMOSAIC_KERNEL = (
    (1.0, 2.0, 1.0),
    (2.0, 4.0, 2.0),
    (1.0, 2.0, 1.0),
)


def _demosaic(mosaic: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Bilinear demosaic as a normalised convolution per channel."""
    n, _, h, w = mosaic.shape
    k = torch.tensor(_DEMOSAIC_KERNEL, device=mosaic.device, dtype=mosaic.dtype)
    k = k.view(1, 1, 3, 3)
    chans = []
    for c in range(3):
        mask = masks[c]  # (H,W)
        num = F.conv2d(mosaic * mask.view(1, 1, h, w), k, padding=1)
        den = F.conv2d(mask.view(1, 1, h, w), k, padding=1)
        chans.append(num / torch.clamp(den, min=1e-6))
    return torch.cat(chans, dim=1)


def _sensor_chain(
    srgb: torch.Tensor,
    profile: dict,
    iso: float,
    seed: int,
    enable: bool,
) -> torch.Tensor:
    """Mosaic -> photon/read noise + PRNU -> demosaic -> ADC quantise.

    Noise is injected on the mosaic, i.e. once per photosite, so after
    demosaic the residual speckle is chroma-dominated the way real sensor
    noise is -- not a flat luminance overlay.
    """
    s = profile["sensor"]
    _, _, h, w = srgb.shape

    # Pad to even dimensions so the 2x2 quad grid is complete.
    ph, pw = h + (h % 2), w + (w % 2)
    if ph != h or pw != w:
        srgb = F.pad(srgb, (0, pw - w, 0, ph - h), mode="replicate")

    srgb = torch.clamp(srgb, 0.0, 1.0)

    if enable:
        bh, bw = srgb.shape[2], srgb.shape[3]
        masks = _bayer_masks(bh, bw, srgb.device, srgb.dtype)  # (3,1,H,W)

        linear = _srgb_to_linear(srgb)
        mosaic = (linear * masks.unsqueeze(0)).sum(dim=1, keepdim=True)  # (N,1,H,W)

        gain = max(1e-3, float(iso) / float(s["base_iso"]))
        full_well = float(s["full_well_e"])
        read_e = float(s["read_noise_e"])

        # Electrons per photosite. Raising ISO means fewer photons behind each
        # output level, which is why high-ISO shadows fall apart.
        electrons = torch.clamp(mosaic, min=0.0) * (full_well / gain)

        n = electrons.shape[0]
        # Shot and read noise are independent zero-mean Gaussians, so their sum
        # is a single Gaussian with the variances added. Fusing them is exactly
        # equivalent and costs one RNG draw instead of two.
        sigma = torch.sqrt(torch.clamp(electrons, min=0.0) + read_e**2)
        read = _randn(n, bh, bw, seed, srgb.device, srgb.dtype)
        prnu = _randn(n, bh, bw, seed + 1, srgb.device, srgb.dtype)

        electrons = electrons + sigma * read
        electrons = electrons * (1.0 + float(s["prnu"]) * prnu)
        noisy = electrons * (gain / full_well)

        srgb = _linear_to_srgb(_demosaic(noisy, masks))

    # ADC: the quantisation step itself is part of the look.
    bits = int(s.get("adc_bits", 8))
    levels = float(2**bits - 1)
    srgb = torch.round(torch.clamp(srgb, 0.0, 1.0) * levels) / levels

    return srgb[:, :, :h, :w]


# ---------------------------------------------------------------------------
# Codec (DCT quantisation + 4:2:0 chroma subsampling)
# ---------------------------------------------------------------------------

_LUM_QUANT = (
    (16, 11, 10, 16, 24, 40, 51, 61),
    (12, 12, 14, 19, 26, 58, 60, 55),
    (14, 13, 16, 24, 40, 57, 69, 56),
    (14, 17, 22, 29, 51, 87, 80, 62),
    (18, 22, 37, 56, 68, 109, 103, 77),
    (24, 35, 55, 64, 81, 104, 113, 92),
    (49, 64, 78, 87, 103, 121, 120, 101),
    (72, 92, 95, 98, 112, 100, 103, 99),
)
_CHR_QUANT = (
    (17, 18, 24, 47, 99, 99, 99, 99),
    (18, 21, 26, 66, 99, 99, 99, 99),
    (24, 26, 56, 99, 99, 99, 99, 99),
    (47, 66, 99, 99, 99, 99, 99, 99),
    (99, 99, 99, 99, 99, 99, 99, 99),
    (99, 99, 99, 99, 99, 99, 99, 99),
    (99, 99, 99, 99, 99, 99, 99, 99),
    (99, 99, 99, 99, 99, 99, 99, 99),
)


def _dct_matrix(device, dtype) -> torch.Tensor:
    n = torch.arange(8, device=device, dtype=dtype)
    m = torch.cos(math.pi * (2.0 * n[None, :] + 1.0) * n[:, None] / 16.0)
    m = m * math.sqrt(2.0 / 8.0)
    m[0] = m[0] * math.sqrt(0.5)
    return m


def _quant_table(base, quality: float, device, dtype) -> torch.Tensor:
    q = float(min(100.0, max(1.0, quality)))
    scale = 5000.0 / q if q < 50.0 else 200.0 - 2.0 * q
    t = torch.tensor(base, device=device, dtype=dtype)
    t = torch.floor((t * scale + 50.0) / 100.0).clamp(1.0, 255.0)
    return t


def _blocked(x: torch.Tensor, fn) -> torch.Tensor:
    """Apply fn to each 8x8 block of an (N,C,H,W) tensor."""
    n, c, h, w = x.shape
    bh, bw = h // 8, w // 8
    blocks = x[:, :, : bh * 8, : bw * 8].reshape(n, c, bh, 8, bw, 8)
    blocks = blocks.permute(0, 1, 2, 4, 3, 5)  # (N,C,bh,bw,8,8)
    blocks = fn(blocks)
    blocks = blocks.permute(0, 1, 2, 4, 3, 5)
    return blocks.reshape(n, c, bh * 8, bw * 8)


def _codec_component(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """DCT -> quantise -> dequantise -> IDCT for one component of one frame.

    ``x`` is already in 8-bit level units, which is what makes the integer
    rounding meaningful: JPEG quantises ISO/IEC 10918 levels, not floats.
    """
    m = _dct_matrix(x.device, x.dtype)

    def fwd(blocks):
        return m @ blocks @ m.transpose(-1, -2)

    quantised = _blocked(x, lambda b: torch.round(fwd(b) / table))
    return _blocked(quantised, lambda b: m.transpose(-1, -2) @ (b * table) @ m)


def _jpeg(srgb: torch.Tensor, quality: float, subsample: bool) -> torch.Tensor:
    """8x8 DCT quantisation in YCbCr, with optional 4:2:0 chroma subsampling."""
    n, _, h, w = srgb.shape
    # Pad to whole 16x16 superblocks so luma and 4:2:0 chroma both land on
    # complete 8x8 block grids.
    ph = ((h + 15) // 16) * 16
    pw = ((w + 15) // 16) * 16
    if ph != h or pw != w:
        srgb = F.pad(srgb, (0, pw - w, 0, ph - h), mode="replicate")

    r, g, b = srgb[:, 0:1], srgb[:, 1:2], srgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b

    lum_t = _quant_table(_LUM_QUANT, quality, srgb.device, srgb.dtype).view(1, 1, 8, 8)
    chr_t = _quant_table(_CHR_QUANT, quality, srgb.device, srgb.dtype).view(1, 1, 8, 8)

    # Luma is level-shifted to signed 8-bit, exactly as the standard requires.
    y = (_codec_component(y * 255.0 - 128.0, lum_t) + 128.0) / 255.0

    chroma = torch.cat([cb, cr], dim=1)
    if subsample:
        # 4:2:0: chroma is transmitted at half resolution on both axes.
        chroma = F.avg_pool2d(chroma, 2)
    chroma = _codec_component(chroma * 255.0, chr_t) / 255.0
    if subsample:
        chroma = F.interpolate(
            chroma, size=(ph, pw), mode="bilinear", align_corners=False
        )

    cb = chroma[:, 0:1]
    cr = chroma[:, 1:2]
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.clamp(torch.cat([r, g, b], dim=1), 0.0, 1.0)[:, :, :h, :w]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def _resolve_style(style: str, params: dict) -> dict:
    out = dict(params)
    out["_raw"] = False
    for key, offset in PHOTOGRAPHIC_STYLES.get(style, {}).items():
        if key == "_raw":
            out["_raw"] = True
            continue
        if key == "highlights":
            out["highlight_rolloff"] = min(1.0, out["highlight_rolloff"] + offset)
            continue
        out[key] = out.get(key, 0.0) + offset
    return out


def resolve_isp(profile: str, style: str = "Standard") -> dict:
    """Resolved ISP parameter dict: profile defaults plus ``style`` offsets.

    Exposed for callers that need to read or vary one parameter (the grading
    solver) without duplicating the style resolution or the profile layout.
    """
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; have {sorted(PROFILES)}")
    return _resolve_style(style, dict(PROFILES[profile]["isp"]))


def render(
    image: torch.Tensor,
    profile: str = "iphone_14_pro",
    mode: str = "photo",
    iso: float = 64.0,
    exposure_ev: float = 0.0,
    aperture: float = 0.0,
    focus: float = 0.0,
    style: str = "Standard",
    seed: int = 0,
    strength: float = 1.0,
    depth_map: torch.Tensor | None = None,
    render_mp: float = 0.0,
    isp_overrides: dict | None = None,
) -> torch.Tensor:
    """Run the full ISP chain. ``image`` is (N,H,W,3) in [0,1].

    ``isp_overrides`` replaces individual resolved ISP parameters after the
    profile defaults and the ``style`` offsets have been applied. It exists so
    the grading solver can vary one knob without reimplementing the pipeline;
    an override is the *final* value, not an offset.
    """
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; have {sorted(PROFILES)}")
    if mode not in ("photo", "portrait", "raw"):
        raise ValueError(f"unknown mode {mode!r}")

    prof = PROFILES[profile]
    src = image
    if src.shape[-1] == 4:
        src = src[..., :3]
    src = src.contiguous()

    n, h, w, _ = src.shape

    # Optionally resample to a true capture resolution so radii, noise grain
    # and 8x8 codec blocks land at physically correct scale.
    if render_mp and render_mp > 0.0:
        scale = math.sqrt((render_mp * 1_000_000.0) / (h * w))
        if abs(scale - 1.0) > 0.01:
            nh, nw = max(16, int(round(h * scale))), max(16, int(round(w * scale)))
            t = src.permute(0, 3, 1, 2)
            src = F.interpolate(
                t, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True
            )
            src = torch.clamp(src, 0.0, 1.0).permute(0, 2, 3, 1)
            n, h, w, _ = src.shape

    p = _resolve_style(style, dict(prof["isp"]))
    if isp_overrides:
        for key, value in isp_overrides.items():
            if not key.startswith("_") and key != "wb_gain":
                p[key] = float(value)
    optics = prof["optics"]
    codec = prof["codec"]

    if mode == "raw" or p["_raw"]:
        do_isp = False
    else:
        do_isp = True

    x = src.permute(0, 3, 1, 2)  # (N,3,H,W)
    linear = _srgb_to_linear(x)

    # --- optics (these happen at the lens, before the sensor) --------------
    if depth_map is not None and mode != "raw":
        depth = depth_map
        if depth.shape[-1] > 1:
            depth = depth[..., :1]
        d = depth.permute(0, 3, 1, 2)
        if d.shape[2] != h or d.shape[3] != w:
            d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
        f_number = aperture if aperture > 0.0 else (1.4 if mode == "portrait" else 8.0)
        # In portrait mode ``aperture`` means iOS's simulated f-stop — a look
        # dial in the Camera app (f/1.4-f/16), not a lens. Apple's bokeh is
        # synthetic, so the floor drops to let the strong look be reachable.
        # Photo mode stays a real lens and keeps the physical f/1.2 floor.
        floor = 1.0 if mode == "portrait" else 1.2
        linear = _depth_of_field(linear, d, f_number, focus, floor=floor)

    linear = _lens_distortion(linear, float(optics.get("distortion_k1", 0.0)))
    linear = _lateral_ca(linear, float(optics["ca_px"]))
    linear = _vignette(linear, float(optics["vignette_k"]))
    # Scatter arrives after the falloff it partly fills back in, and the shutter
    # averages whatever the sensor finally saw, so both of these sit last.
    linear = _lens_flare(
        linear,
        float(optics.get("flare_amount", 0.0)),
        float(optics.get("flare_threshold", 0.72)),
    )
    linear = _motion_blur(
        linear,
        float(optics.get("motion_blur_px", 0.0)),
        float(optics.get("motion_blur_angle", 0.0)),
    )

    # --- ISP ---------------------------------------------------------------
    if do_isp:
        gains = torch.tensor(
            p.get("wb_gain", (1.0, 1.0, 1.0)), device=linear.device, dtype=linear.dtype
        )
        gains = (
            gains
            / (
                gains * torch.tensor(_LUMA, device=linear.device, dtype=linear.dtype)
            ).sum()
        )

        temp = p.get("wb_temperature", 0.0)
        tint = p.get("wb_tint", 0.0)
        if temp or tint:
            gains = gains * torch.tensor(
                [
                    1.0 + 0.30 * temp + 0.04 * tint,
                    1.0 - 0.12 * tint,
                    1.0 - 0.25 * temp + 0.04 * tint,
                ],
                device=linear.device,
                dtype=linear.dtype,
            )
            gains = (
                gains
                / (
                    gains
                    * torch.tensor(_LUMA, device=linear.device, dtype=linear.dtype)
                ).sum()
            )

        linear = linear * gains.view(1, 3, 1, 1)

        linear = _global_tone(
            linear,
            exposure_ev,
            float(p.get("contrast", 0.0)),
            float(p.get("shadow_lift", 0.0)),
            float(p.get("highlight_rolloff", 0.0)),
        )
        linear = _local_tone_map(linear, float(p.get("hdr_strength", 0.0)))
        linear = _color_science(
            linear,
            float(p.get("vibrance", 0.0)),
            float(p.get("skin_protection", 0.0)),
            float(p.get("shadow_tint", 0.0)),
            float(p.get("highlight_warmth", 0.0)),
        )

    srgb = _linear_to_srgb(linear)

    if do_isp:
        srgb = _sharpen(
            srgb, float(p.get("texture", 0.0)), float(p.get("clarity", 0.0))
        )

    srgb = _sensor_chain(srgb, prof, iso, seed, enable=True)

    if do_isp:
        srgb = _jpeg(
            srgb,
            float(codec.get("quality", 85)),
            bool(codec.get("chroma_subsample", True)),
        )
        lift = float(p.get("black_lift", 0.0))
        if lift > 0.0:
            srgb = lift + (1.0 - lift) * srgb

    out = srgb.permute(0, 2, 3, 1)

    if strength < 1.0:
        out = torch.lerp(src, out, float(strength))

    return torch.clamp(out, 0.0, 1.0)


# ---------------------------------------------------------------------------
# ComfyUI node
# ---------------------------------------------------------------------------


class CameraIsp:
    """Apply a physical camera + ISP pipeline to an image."""

    CATEGORY = "animalens/camera"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE",)
    DESCRIPTION = (
        "Deterministic camera emulation: optics, sensor noise, ISP tone and "
        "colour science, and a real DCT codec stage."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "profile": (list(PROFILES.keys()),),
                "mode": (["photo", "portrait", "raw"], {"default": "photo"}),
                "iso": ("INT", {"default": 64, "min": 25, "max": 6400, "step": 1}),
                "exposure_ev": (
                    "FLOAT",
                    {"default": 0.0, "min": -3.0, "max": 3.0, "step": 0.05},
                ),
                "aperture": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 22.0,
                        "step": 0.1,
                        "tooltip": "0 = auto (f/8 photo, f/1.4 portrait). In photo mode this is a real lens: f/1.78 on a 24mm-equivalent phone still has deep focus, so stay near f/8. In portrait mode it is iOS's simulated f-stop (a look dial, f/1.0-f/16), not a lens.",
                    },
                ),
                "focus": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "0 = auto-focus on the nearest part of the centre. Otherwise the depth value to focus on.",
                    },
                ),
                "style": (list(PHOTOGRAPHIC_STYLES.keys()), {"default": "Standard"}),
                "render_mp": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 48.0,
                        "step": 0.5,
                        "tooltip": "0 = stay at input resolution. 12 = resample to 12MP first so grain, halo and codec blocks are the right physical size.",
                    },
                ),
                "strength": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                "depth_map": ("IMAGE",),
            },
        }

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
    ):
        return (
            render(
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
            ),
        )


NODE_CLASS_MAPPINGS = {"AnimalensCameraIsp": CameraIsp}
NODE_DISPLAY_NAME_MAPPINGS = {"AnimalensCameraIsp": "Camera ISP (deterministic)"}
