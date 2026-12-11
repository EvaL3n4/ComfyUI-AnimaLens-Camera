# AnimaLens-Camera

Deterministic camera + ISP emulation for ComfyUI. Two nodes: **Camera ISP
(deterministic)** and **Camera ISP (graded)**, which adds a candid-photo
scorecard and an optional solver.

Most "camera look" nodes are emulating _film_: halation, pro-mist, atmospheric haze,
emulsion grain. A phone produces none of those. What makes an iPhone photo look like
an iPhone photo is the stuff downstream of the sensor — local tone mapping, a lifted
toe in the tone curve, sharpening halos, 4:2:0 chroma bandwidth, and 8-bit
quantisation. This node models that chain instead.

## The pipeline

Ordered the way a real camera does it, not the way a filter stack happens to be
coded:

```
lens      depth of field -> radial distortion -> lateral CA -> vignette
          -> veiling glare -> shutter motion   (all in linear light)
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

The lens stages are ordered by when the light actually reaches each one. Distortion
is geometry and comes before anything that depends on where in the frame it is.
Glare arrives after the falloff it partly fills back in. The shutter averages
whatever the lens delivered, so motion is the last thing at the glass. All of it
happens in linear light, before the tone curve, so a highlight under glare rolls off
the way a real one does instead of being clipped first and lifted later.

One deliberate deviation from that diagram: `_sensor_chain` is _executed_ after the
ISP block, on the encoded frame, and converts back to linear internally to mosaic it.
Noise therefore lands on a display-referred frame rather than on the raw signal the
tone curve saw. The mosaic, the √electrons shot noise and the demosaic are all
physically right; the ordering is a shortcut. Moving it would change every existing
render, so it stands until the sensor stage is rewritten.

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

## Lens character: distortion, glare, motion

Three more stages run at the lens, all driven from `optics` in `profiles.json`.
Nothing on the node turns them on or off; a profile _is_ a camera, and these are
what the glass does. Set any of them to `0` to remove one.

| Key                 | Unit                      | Meaning                                    |
| ------------------- | ------------------------- | ------------------------------------------ |
| `distortion_k1`     | dimensionless             | Brown radial term. Negative is pincushion. |
| `flare_amount`      | gain on scattered energy  | Veiling glare. `0` is a perfect coating.   |
| `flare_threshold`   | linear luminance          | What counts as bright enough to scatter.   |
| `motion_blur_px`    | px of shutter path @ 12MP | Handheld smear. `0` is a tripod.           |
| `motion_blur_angle` | degrees clockwise from +x | Direction of that smear.                   |

`distortion_k1` and `motion_blur_px` are expressed against the lens and the shutter,
not the frame, so they scale the same way `ca_px` does: half a pixel at 12MP is
below the sampling limit in a 1024px preview and correctly does nothing there. The
shipped defaults are in that regime on purpose — a 0.8 px smear at 12MP is 0.23 px at
1024², under the 0.25 px no-op gate, so **no built-in profile visibly blurs at preview
size**. Raise `motion_blur_px` to 6–24 if you want to see the shutter at 1MP.

**Each effect moves a known metric**, which is what makes it safe to add them to a
pipeline that is being scored. Full renders, one variable at a time, one real photo:

| Change                | `highlight_clip` | `saturation_mean` | `local_contrast` | `color_cast` |
| --------------------- | ---------------- | ----------------- | ---------------- | ------------ |
| `flare_amount` 0.10   | +0.023           | −0.083            | −0.002           | −0.013       |
| `flare_amount` 0.30   | +0.079           | −0.139            | −0.005           | −0.030       |
| `motion_blur_px` 8    | −0.002           | −0.008            | **−0.014**       | −0.000       |
| `motion_blur_px` 24   | −0.002           | −0.015            | **−0.020**       | −0.001       |
| `distortion_k1` −0.02 | −0.001           | +0.003            | +0.000           | +0.000       |

Read that table as a set of regression targets, not as a reason to dial an effect for
its own score. Glare **lowers** `saturation_mean` and `color_cast` — neutral fog pulls
the channel means together, so a frame sitting above its cast band drifts back toward
it while a frame already inside the band gets pushed out the bottom. It costs
`highlight_clip` on a frame with headroom to spare. Motion blur costs `local_contrast`
(averaging across an edge) and a smaller but real `saturation_mean` (averaging across a
colour boundary); motion's saturation loss is more than half its local_contrast loss at
both lengths measured. Distortion moves nothing, because no metric in this rubric
measures geometry — it is visible to the eye and invisible to the grader, which is the
correct outcome for a stage that only warps.

Two notes on where these land in the chain, both measured rather than assumed:

- Glare is added **before** the ISP tone curve, so `highlight_rolloff` gets a say in
  what survives. How much of the added light ends up as clipping is therefore a
  function of the profile's rolloff and of how much headroom the frame has: on a frame
  that barely clips, the added glow is compressed away and `highlight_clip` can even
  fall slightly. The table's positive rows are a frame that clipped to begin with.
- Motion blur is applied at the **end** of the lens, after glare, because a shutter
  averages the frame the lens delivered — the scatter has already happened by then.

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

`Camera ISP (graded)` takes all of these plus `bands_json`, `auto_grade` and
`grade_size` — see [Grading the result](#grading-the-result).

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

## Grading the result

`Camera ISP (graded)` runs the same pipeline and adds a text report: the render
scored against a candid-photo rubric, metric by metric, with the solver's
decisions appended. Everything below happens after the render, so the image is
identical to the plain node when `auto_grade` is off.

The rubric is `lora-eval/candid_evaluator.py`, the same module the schedule
sweep and the LoRA AutoTuner use. It measures ten axes — highlight clipping,
shadow crush, saturation mean and clipping, global and local contrast, grain,
depth of field, colour cast, skin detail — and prices each against a band. The
default block is calibrated on the owner's own phone photos.

The module is imported from `sys.path`, `$ANIMALENS_LORA_EVAL`, `/opt/lora-eval`
(the Modal image), or the sibling `lora-eval/` checkout, in that order. If none
exist the node still renders and says the grade is disabled.

### The bands are scale-bound

`grain`, `local_contrast` and `skin_detail` are measured on the pixel grid, so a
band calibrated on 4032px photos does not describe a 1024px render. The same
photo, measured at two sizes through this module's resampler:

| short side                | `grain` |
| ------------------------- | ------- |
| 4032 (capture resolution) | ~0.0060 |
| 768                       | ~0.0029 |

Two consistent choices, pick one:

- `grade_size = 0` and `render_mp = 12` — grade at capture resolution, against
  bands calibrated on full-size photos.
- `grade_size = 768` — grade a 768px proxy render, against bands recalibrated at 768. Costs roughly a tenth of the renders.

```bash
# bands measured at the size you will grade at; paste into bands_json
python grade.py --calibrate ~/photos/candid --size 768

# score any image on disk, no ComfyUI needed
python grade.py --score render.png --size 768
```

`--size` must match `grade_size`. Without it, photos and renders are measured at
different scales and the comparison is meaningless.

### Reading the report

`saturation_clip` is a _fraction of clipped pixels_, so its calibrated lower edge
(the p10 of a mostly-zero population) is meaningless as a minimum and is clamped
to 0 before scoring — otherwise a perfectly clean render gets docked for being
clean. `color_cast` keeps its lower edge, because it is a magnitude: real photos
all carry some drift, so a dead-neutral render legitimately reads low.

Two bands in the default block are wide enough that they only catch disasters:
`dof_ratio` spans 0.29–3.07 and `color_cast` runs to 0.36. Seven of the ten do
the work.

### auto_grade

With `auto_grade` on, the node bisects the ISP parameter that owns each broken
metric until the metric re-enters its band. Cost: about ten proxy renders per
broken metric, over two rounds, plus one full-resolution render. The proxy's
short side is `grade_size` when set, otherwise the frame's short side clamped
from above at 768px, so the solve never pays for 12MP and never upscales a small
input.

Ownership is the whole design:

| metric                                | parameter                       | why                                                                       |
| ------------------------------------- | ------------------------------- | ------------------------------------------------------------------------- |
| `highlight_clip`                      | `highlight_rolloff`             | the knee is what stops clipping                                           |
| `shadow_crush`                        | `black_lift`                    | applied last, so it sets the floor exactly                                |
| `saturation_clip` / `saturation_mean` | `vibrance`                      | opposite edges of one dial                                                |
| `global_contrast`                     | `contrast`, then `hdr_strength` | the local tone map undoes most of `contrast`; compression is the fallback |
| `local_contrast`                      | `clarity`                       | 2% band, matches the 5px high-pass                                        |
| `skin_detail`                         | `texture`                       | it is a sharpness ratio; the only way down is less sharpening             |

Bisection targets the near band edge, 2% of the soft width inside it, so the
answer is the _closest_ legal value rather than a value in the middle of the
band — and it lands far enough in that a pixel of proxy-vs-final grain will not
flip it back out. A move that cannot reach even the soft edge is not applied at
all: past that point the band score is 0 either way, so the distortion would be
pure loss. `skin_detail` is excluded entirely when the frame has no skin mask,
since the evaluator reports it as 0 there and a solver taking that at face value
would max out sharpening on every skinless frame.

`grain`, `dof_ratio` and `color_cast` are **never tuned**. Grain belongs to the
sensor (`iso`, `full_well_e`, `read_noise_e`), `dof_ratio` to the optics
(`vignette_k`, `ca_px`), and `color_cast` is sign-blind, so no monotone
direction exists. The report names the cause instead of moving the knob:
tuning them would make the node tell a physical lie.

### What the score is not

It is not the objective. A handheld night photo legitimately clips highlights and
smears detail, and every effect worth adding costs points — motion blur lowers
`local_contrast`, flare lowers saturation and colour cast while pushing highlights
toward the clip line, hot pixels raise `local_contrast`. Read the report as a
scoreboard, and the solver as a "get back in the band" tool rather than a
maximiser.

## Adding a camera

`profiles.json` holds one block per body. Every number is physical, not a taste
slider: `full_well_e`, `read_noise_e`, `prnu`, `adc_bits`, `vignette_k`, `ca_px`,
`distortion_k1`, `flare_amount`, `motion_blur_px`. Copy a block, change the
numbers, and the node picks it up on next boot. Values in `isp` are ISP defaults
expressed 0..1 and are what the `style` offsets act on. The four lens keys a
profile may omit default to zero, so a hand-written block still renders — but a
missing key is a stage that silently does nothing, which is what
`test_new_profiles_carry_the_effects` exists to catch.

## Honest limits

This cannot reproduce **Deep Fusion**. That is a learned multi-frame fusion stage
that synthesises plausible micro-texture; no closed-form filter recreates it. What
this does match is its _statistics_ — the contrast curve, the noise spectrum, the
sharpening profile, and the chroma bandwidth. That is a high ceiling, but it is a
ceiling.

It does not model rolling shutter, lens ghosts (distinct from glare: the discrete
aperture-shaped reflections), hot pixels, or the per-unit sensor banding some bodies
show. Those are additive rather than prerequisite; the lens stage now shows where
each one lands.

One measurement caveat found while wiring glare and motion in: `candid_evaluator.measure`
accumulates its per-channel means in float32, and `np.mean(axis=0)` over a wide
float32 matrix loses precision as the frame grows. At 24MP the three channel means
come back wrong by up to 10% while the whole-frame mean stays correct, which
corrupts `color_cast` and nothing else — the isolated same frame reads 0.18 in
float32 against a true 0.13. Below ~2MP the error is under 1e-4. Since `color_cast`
is a 0.06-weight metric and the band is wide, this is a real but bounded
distortion; it is a second reason (grain scale is the first) to calibrate at the
size you grade at rather than trusting one size's numbers across another.

## Provenance

The tanh-limited two-scale sharpening follows the formulation in
[MONKEYFOREVER2/ComfyUI-CameraForensicRealism](https://github.com/MONKEYFOREVER2/ComfyUI-CameraForensicRealism)
(MIT), which is the cleanest halo-suppressed unsharp mask in the ecosystem.
Everything else is written from first principles against published sensor and ISP
behaviour. Sensor noise, demosaic, Oklab conversion, DCT quantisation and chroma
subsampling are all standard published algorithms.
