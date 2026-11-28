# AnimaLens-Camera

Deterministic camera + ISP emulation for ComfyUI. One node: **Camera ISP (deterministic)**.

Most "camera look" nodes are emulating _film_: halation, pro-mist, atmospheric haze,
emulsion grain. A phone produces none of those. What makes an iPhone photo look like
an iPhone photo is the stuff downstream of the sensor — local tone mapping, a lifted
toe in the tone curve, sharpening halos, 4:2:0 chroma bandwidth, and 8-bit
quantisation. This node models that chain instead.

## The pipeline

Ordered the way a real camera does it, not the way a filter stack happens to be
coded:

```
lens      lateral CA -> vignette (in linear light)
sensor    Bayer mosaic -> shot + read noise + PRNU -> bilinear demosaic -> ADC
ISP       white balance -> exposure -> global tone -> local tone map (Durand)
          -> Oklab colour science -> display encode -> two-scale sharpening
codec     8x8 DCT quantisation in YCbCr + 4:2:0 chroma subsampling
```

Two consequences of doing it in this order, both of which matter:

- **Noise is injected on the mosaic**, i.e. once per photosite, before demosaic.
  That is why the residual speckle comes out chroma-dominated and shadow-resident
  instead of being a flat luminance overlay.
- **Shot noise is `sqrt(electrons)`**, so it scales with ISO and with signal. It is
  not a constant-strength grain slider.

## Why `f/1.78` doesn't mean what it looks like

An iPhone 14 Pro main camera is 24mm-equivalent at f/1.78. Its hyperfocal distance
is `24² / (1.78 × 0.03) ≈ 10.8 m`. Everything from ~5.4 m to infinity is sharp, and a
subject at 1 m has about 20 cm of depth of field. **Normal photo mode is essentially
sharp everywhere.** The creamy shallow-focus look people associate with iPhones is
_Portrait mode_, which is synthetic depth-map bokeh.

So `aperture = 0` (auto) resolves to:

| Mode       | Aperture | Meaning                                                     |
| ---------- | -------- | ----------------------------------------------------------- |
| `photo`    | f/8      | Near-sharp throughout. This is most iPhone photos.          |
| `portrait` | f/1.4    | Synthetic bokeh; needs a `depth_map` to do anything.        |
| `raw`      | —        | Optics + sensor only. No tone map, no sharpening, no codec. |

In `photo` mode this is a real lens, and the physical floor is f/1.2.

### Portrait's aperture is not a lens

Worth knowing before you tune it: **a phone telephoto does not give stronger optical
bokeh than the main lens.** A 77mm-equivalent phone lens sits behind a much smaller
sensor at a larger f-number, which makes its depth of field about _twice as wide_ as
the 24mm main's — a background at infinity is only marginally blurrier. (DXOMARK
measured exactly this across a 24mm and a 77mm smartphone pair.)

Which means iPhone Portrait mode is **entirely synthesised**, and the f/1.4–f/16
slider in Apple's Camera app is a look dial, not an aperture. This node models it
that way: in `portrait` mode `aperture` means _iOS's simulated f-stop_, the floor
drops to f/1.0 so the exaggerated look is reachable, and the blur is applied
symmetrically to foreground and background — which is what Apple does, and what a
real lens does too.

Measured strength, as the width a sharp 2px bar spreads to at 1024²:

| Mode / aperture              | Spread |
| ---------------------------- | ------ |
| `photo` f/8                  | 4 px   |
| `portrait` f/2.2             | 10 px  |
| `portrait` f/1.4 (default)   | 12 px  |
| `portrait` f/1.0 (strongest) | 18 px  |

For reference, Apple's own default simulated aperture is around f/2.8–f/4.5, so the
f/1.4 default here is already more dramatic than a stock iPhone portrait.

In `photo` mode, pass an explicit aperture only when it is physically true — e.g.
f/1.78 on a close-up subject at ~1 m.

## Inputs

| Input         | Notes                                                                   |
| ------------- | ----------------------------------------------------------------------- |
| `profile`     | `iphone_14_pro`, `iphone_16_pro`, `generic_android`, `canon_r5`         |
| `mode`        | `photo` / `portrait` / `raw`                                            |
| `iso`         | Drives shot noise. 64 is base; 800 is visibly grainy in shadows.        |
| `exposure_ev` | Applied before the tone curve, so it composes with the rolloff.         |
| `aperture`    | `0` = auto per mode. Real lens in `photo`, iOS look dial in `portrait`. |
| `focus`       | Depth value to focus on. `0` = auto (nearest part of the centre).       |
| `style`       | Recipe.8 Photographic Style as parameter offsets.                       |
| `render_mp`   | `0` = stay at input resolution. `12` = resample to 12MP first.          |
| `strength`    | Blend back toward the input.                                            |
| `seed`        | Seeds every stochastic stage.                                           |
| `depth_map`   | Optional. 0 = near, 1 = far. Unlocks DOF and Portrait mode.             |

### `render_mp` — the one setting people get wrong

ISP artifacts come in two kinds, and only one scales with the image:

- **Frame-relative** — the local tone-mapping base layer and the clarity band are
  fractions of the frame (5% and 2% of the short side). These look right at any
  resolution, so a 1024² render and a 12MP render get the same _look_.
- **Sensor-fixed** — grain (one sample per photosite), the fine USM radius, the
  8×8 codec blocks, and 4:2:0 chroma all live on the real sensor's pixel grid.
  A 12MP sensor has 4032×3024 photosites; a 1024² render has 1.05M. So at low
  resolution the grain is _coarser_ relative to the frame and the codec blocks
  _larger_ than a real iPhone's.

- `render_mp = 0` — run at input resolution. Right look, wrong grain/block scale.
- `render_mp = 12` — resample to ~12MP first. Every artifact lands at true scale;
  this is what "as if shot on an iPhone" actually means. Costs more compute.

## Performance

Measured on 4 CPU threads (no GPU run recorded — the dev box's GPU is below this
torch build's floor, so treat CUDA figures as unverified):

| render                 | time   |
| ---------------------- | ------ |
| 512²                   | 0.12 s |
| 1024²                  | 0.56 s |
| 2048²                  | 2.4 s  |
| 1024² → `render_mp=12` | 9.0 s  |

The dominant costs are the Oklab colour science and the sensor noise, both
memory-bound and both scale linearly with pixels. Large-radius blurs are O(1) in
radius (they run on a decimated copy and upsample), so the tone-map base layer
does not blow up at 12MP.

## Determinism

All stochastic stages draw from per-image CPU `torch.Generator` instances seeded
from `seed` and the batch index. The same `(image, params, seed)` always produces
identical pixels — across devices, processes, and ComfyUI runs. Nothing reads or
writes the global torch RNG, so re-running a workflow gives the same image even if
an upstream sampler changed.

Generating on CPU even when the target is CUDA is deliberate: it is what makes the
result device-independent. The cost is that sensor noise does not get GPU
acceleration, which is why it is one of the two dominant stages at 12MP. Also note
that shot and read noise are fused into a single draw — they are independent
zero-mean Gaussians, so their sum is one Gaussian with the variances added.

Per-frame seeding means each frame in a batch gets independent grain, and a frame's
grain depends on its position in the batch. That is the intended behaviour; it stops
batched generation from stamping one noise field across every frame.

## Adding a camera

`profiles.json` holds one block per body. Every number is physical, not a taste
slider: `full_well_e`, `read_noise_e`, `prnu`, `adc_bits`, `vignette_k`, `ca_px`.
Copy a block, change the numbers, and the node picks it up on next boot. Values in
`isp` are ISP defaults expressed 0..1 and are what the `style` offsets act on.

## Honest limits

This cannot reproduce **Deep Fusion**. That is a learned multi-frame fusion stage
that synthesises plausible micro-texture; no closed-form filter recreates it. What
this does match is its _statistics_ — the contrast curve, the noise spectrum, the
sharpening profile, and the chroma bandwidth. That is a high ceiling, but it is a
ceiling.

It also does not model motion blur, rolling shutter, lens flare/ghosting, hot pixels,
or the per-unit sensor banding some bodies show. Those are additive, not
prerequisite; a `raw`-mode pass is a clean place to graft them on.

## Provenance

The tanh-limited two-scale sharpening follows the formulation in
[MONKEYFOREVER2/ComfyUI-CameraForensicRealism](https://github.com/MONKEYFOREVER2/ComfyUI-CameraForensicRealism)
(MIT), which is the cleanest halo-suppressed unsharp mask in the ecosystem.
Everything else is written from first principles against published sensor and ISP
behaviour. Sensor noise, demosaic, Oklab conversion, DCT quantisation and chroma
subsampling are all standard published algorithms.
