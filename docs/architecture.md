# Architecture Overview

`playless` is a modular rhythm game runtime licensed under **MPL-2.0**. It is designed to serve desktop players, native mobile shells, WebGPU browsers, headless cloud renderers, and chart editors from a single Rust core.

## 1. Layered Design

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  Layer 1 — Chart Format & Container                                     │
│  playless-package (.pzp ZIP64) · playless-pzc (pzc/1 AST & compiler)    │
├─────────────────────────────────────────────────────────────────────────┤
│  Layer 2 — Game Modes                                                   │
│  playless-mode-api (GameMode trait) · playless-mode-phigros (phigros/1) │
├─────────────────────────────────────────────────────────────────────────┤
│  Layer 3 — Rhythm Runtime & Engine Services                             │
│  playless-core · playless-draw · playless-input · playless-audio        │
│  playless-assets · playless-video · playless-gameplay · playless-runtime│
│  playless-ui · playless-render                                          │
├─────────────────────────────────────────────────────────────────────────┤
│  Layer 4 — Platform Hosts                                               │
│  playless-platform-headless · playless-platform-web (WebGPU)            │
│  playless-platform-mobile (C-ABI / JNI) · playless-cli                  │
└─────────────────────────────────────────────────────────────────────────┘
```

- **Mode isolation**: Layer 3 has no knowledge of mode-specific concepts (judge lines, lanes, note types, or scoring formulas). Modes communicate with the renderer exclusively through `playless-draw::FramePacket` and register chart extensions through `playless-pzc::PzcModeSchema`.
- **Single-facade consumption**: Downstream Rust applications can depend on the umbrella crate `playless` and select subsystems with Cargo features.

## 2. Core Runtime Invariants

### Clock Synchronization & Calibration
- **Audio-to-monotonic PLL clock**: The audio callback publishes lock-free `ClockAnchor { audio_time, host_time, playback_rate, generation }`. The main thread interpolates smoothly with `HostTime` and corrects drift via a bounded phase-locked loop (snapping on discontinuities exceeding 15 ms).
- **Signed musical time & exact beats**: `MusicTime(i64)` represents signed nanoseconds (supporting negative lead-in). `Beat { num: i64, den: i64 }` stores exact reduced rationals. `TempoMap` models strictly positive BPM segments; `MusicalTimeline` layers stops and warps with explicit left/right continuity.
- **Separated render and judgement clocks**: `CalibrationConfig` separates `chart_offset` (unscaled by playback rate) from `audio_latency`, `display_latency`, `visual_offset`, and `input_offset` (scaled by playback rate). `StepContext` passes both `music_time` (visual evaluation) and `judge_time` (input evaluation) so display lead never drops late-window hits.

### Threading & WebGPU Portability
- **Main-thread simulation and rendering**: Simulation (`GameMode`) and GPU submission (`FrameRenderer`) are `!Send`-safe by design to run identically on single-threaded `wasm32-unknown-unknown` and multi-threaded native hosts.
- **Real-time audio and input isolation**: On native platforms, audio mixing and high-rate touch capture run on dedicated OS threads communicating solely via lock-free SPSC ring buffers and atomic anchors, with zero heap allocations inside audio callbacks.
- **Strict WebGPU baseline**: `playless-render` targets `wgpu` with `REQUIRED_FEATURES = Features::empty()` and `webgpu_safe_limits()` so native and browser WebGPU pipelines behave identically without WebGL2 fallbacks.

### Rendering & Shader Sandboxing
- **Layer-agnostic `FramePacket`**: Modes emit ordered `SceneLayer`s (instanced quads/sprites, dynamic triangle meshes, dynamic TrueType glyph runs) and composable `PostFxPass` ranges.
- **Sandboxed WGSL post-processing**: Custom `.wgsl` fragment modules are statically validated by `naga` (`playless-assets::validate_shader_wgsl`) against a fixed 4-binding ABI (`globals`, `src_tex`, `src_sampler`, `fx`), rejecting `discard`, storage buffers, push constants, unbounded loops, and expression/sample budget overflows.

### Determinism & Headless Replay
- **Dual evaluation**: Stateless timeline evaluation supports random-access sampling at arbitrary timestamps; stateful `step()` + `snapshot()`/`restore()` drives live play, deterministic `.pzr` replay verification, and parallel segmented video export.

### External Resource Packs & Assets
- Core crates embed only lightweight Latin UI fonts (~310 KiB total). Skin textures, hit sounds, ending music, and CJK fallback fonts are loaded at runtime from external resource packs or host-supplied byte buffers, keeping all published crates well below crates.io size limits.
