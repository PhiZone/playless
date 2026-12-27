# playless

A native-first, **MPL-2.0** modular rhythm game runtime and **PZC/1** chart engine written in Rust and `wgpu` (**WebGPU-only** on `wasm32`).

## Overview

`playless` separates chart formats, game-mode rules, and runtime services into independent crates that embed cleanly into desktop players, mobile shells, WebGPU browsers, headless cloud renderers, and chart editors:

- **Mode-extensible PZC/1 chart engine (`playless-pzc`)**: Strict JSON AST, rational beat/tempo timeline, statically typed expression engine, 2D boolean geometry, layered property channels, and pluggable `PzcModeSchema` validation.
- **Deterministic gameplay & audio sync (`playless-core`, `playless-audio`, `playless-gameplay`, `playless-runtime`)**: Audio-to-monotonic PLL hybrid clock, separated `render_time` and `judge_time` calibration, sample-accurate hitsound mixing, and deterministic `.pzr` replay evaluation.
- **WebGPU-portable rendering (`playless-render`, `playless-assets`, `playless-video`)**: Layer-agnostic `FramePacket` renderer with dynamic TrueType glyph atlases, GPU YUV video upload, and sandboxed WGSL post-processing shaders validated via `naga`.
- **Phigros game mode (`playless-mode-phigros`)**: Native `phigros/1` PZC support, optional `rpe-compat` loader and RPE-to-PZC migrator, plus runtime-loaded PhiZone/Phira resource packs.

Further reading:
- [Architecture Overview](docs/architecture.md)
- [PZC/1 Chart Format Overview](docs/pzc.md)
- Full PZC specification site: [PhiZone/pzc-docs](https://github.com/PhiZone/pzc-docs)

## Workspace Crates

| Crate | Purpose |
| :--- | :--- |
| `playless` | Unified facade crate re-exporting core modules behind Cargo feature flags |
| `playless-pzc` | Mode-agnostic `pzc/1` AST, parser, serializer, expression engine, geometry, and compiler |
| `playless-package` | `.pzp` ZIP64 container reader/writer, manifest budgets, and BLAKE3 integrity verification |
| `playless-core` | Rational beats, tempo/timeline maps, PLL clock, calibration, and scheduling |
| `playless-draw` | GPU-agnostic draw-list primitives (`FramePacket`, sprites, meshes, text, post-FX) |
| `playless-input` | Timestamped raw input events and lock-free SPSC queues |
| `playless-audio` | Multi-format `symphonia` audio decoding, real-time mixer, and hitsound pool |
| `playless-assets` | Archive lookup, image/animated texture decoding, dynamic font atlas, WGSL shader validation |
| `playless-video` | Video seek control, headless FFmpeg decoding, optional dynamic `libav` shim |
| `playless-gameplay` | Replay recording/verification, snapshots, and offline segmented pre-pass |
| `playless-mode-api` | `GameMode` trait and mode-agnostic viewport/step/evaluation contracts |
| `playless-runtime` | Session lifecycle, clock coordination, and input-to-mode dispatch |
| `playless-ui` | Optional in-game HUD overlays, pause scrubbing, countdown, and result screen |
| `playless-render` | `wgpu` renderer (`FrameRenderer`, post-FX pipeline, GPU video upload) |
| `playless-platform-headless` | Offscreen `wgpu` RGBA readback renderer for CLI and cloud video export |
| `playless-platform-web` | `wasm32-unknown-unknown` WebGPU bindings (`wasm-bindgen`) |
| `playless-platform-mobile` | Shared C-ABI and Android JNI bindings for native mobile hosts |
| `playless-mode-phigros` | Phigros `phigros/1` implementation and optional `rpe-compat` layer |
| `playless-cli` | Developer & server CLI for validation, packing, RPE migration, headless rendering, and playback |

## Quick Start

### Using as a Rust Dependency

Add the `playless` facade crate with the feature set you need:

```toml
[dependencies]
playless = { version = "0.1", features = ["pzc", "phigros", "runtime"] }
```

Available feature flags on `playless`: `pzc`, `assets`, `audio`, `input`, `gameplay`, `runtime`, `render`, `headless`, `ui`, `video`, `desktop-libav`, `phigros`, `rpe-compat`, `full`.

### Building & Testing

```bash
# Run all workspace tests
cargo test --workspace

# Check WebGPU WASM target
cargo check --target wasm32-unknown-unknown -p playless-platform-web

# Generate VitePress PZC reference documentation & JSON Schema
cargo xtask gen-pzc-docs --out target/pzc-docs-generated
```

### CLI Usage (`playless-cli`)

```bash
# Validate a .pzc.json or .pzp package
cargo run --release -p playless-cli -- check-chart path/to/chart.pzp --require-assets

# Pack a chart and its assets into a .pzp container
cargo run --release -p playless-cli -- pack --chart chart.pzc.json --out chart.pzp

# Migrate an RPE chart (.pez/.zip/.json) to PZC/1 (.pzp)
cargo run --release -p playless-cli -- migrate-rpe --chart chart.pez --pzp chart.pzp

# Compare RPE and migrated PZC judgement/frame parity
cargo run --release -p playless-cli -- diff-rpe --chart chart.pez --frames 60

# Render a deterministic PNG frame or export MP4 video (requires ffmpeg in PATH)
cargo run --release -p playless-cli -- render-chart --chart chart.pzp --time-ms 15000 --width 1920 --height 1080 --out frame.png
cargo run --release -p playless-cli -- export-chart-video --chart chart.pzp --width 1920 --height 1080 --fps 60 --duration-secs 120 --out out.mp4
```

### External Resource Packs & Shared Fonts

To keep published crates compact and portable, `playless` does not embed full skin assets or large CJK font files at compile time. Mode-specific default skins live under `assets/respacks/<mode>/` (loaded via `PhigrosResourcePack::from_zip_bytes` / `from_default_pack_dir` or `PLAYLESS_DEFAULT_PACK`) and mode-agnostic CJK fallback fonts live under `assets/fonts/` (loaded via `playless_assets::set_runtime_cjk_fallback_font` / `load_runtime_cjk_fonts_from_dir` or `PLAYLESS_FONTS_DIR`). Both archives are distributed independently alongside releases.

## License

Licensed under the [Mozilla Public License 2.0](LICENSE).
