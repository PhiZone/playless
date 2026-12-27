# AGENTS.md

Engineering rules and verification gates for `PhiZone/playless` (Rust workspace, Edition 2024, MSRV 1.100, MPL-2.0).

## 1. Capability-First Design & Naming
- Name and document public/internal APIs, traits, types, modules, and comments strictly by **what the capability does**, never by caller role or speculative downstream use cases.
- Keep UI widgets, hotkeys, panel layouts, and application-specific workflows out of `playless-*` crates; downstream applications own presentation and interaction UX.

## 2. Layer Boundaries & Multi-Mode Isolation
- Layer 1 (`playless-package`, `playless-pzc`) and Layer 3 (`playless-core`..`playless-render`) must remain strictly mode-agnostic. Game modes extend only via `PzcModeSchema`, `GameMode`, `SceneInspectable`, and `FramePacket`.
- Maintain the three orthogonal chart versioning axes (`format: "pzc/1"`, `mode: "<id>/<major>"`, `requires: [...]`). Never couple chart specs to crate SemVer or version ranges.
- Keep `GameMode` and `FrameRenderer` `!Send`-safe for `wasm32-unknown-unknown`, targeting WebGPU strictly (`REQUIRED_FEATURES = Features::empty()`, no WebGL2 fallback), with zero heap allocations inside real-time audio callbacks.

## 3. Repository Hygiene & Packaging
- Keep this repository **kernel-only**: never commit demo shells, brainstorm drafts, handoff prompts, machine-specific absolute paths, golden image binaries, or tests that depend on external or private files; all in-repo tests must be self-contained.
- Do not duplicate directories that already self-exclude via their own `.gitignore` in the root `.gitignore`.
- Never use cross-directory `include_bytes!` or embed full resource packs or large CJK fonts in crates. Keep optional tooling features (`schema`) off by default so `wasm32` and crates.io packages stay lean.
- Use concise, formal engineering prose in code, comments, and docs—avoid internal milestone labels, retired format tags, or colloquial phrasing. Keep `docs/architecture.md` a concise first-look overview; full format reference lives in `PhiZone/pzc-docs`.

## 4. Single Source of Truth & Live Version Verification
- PZC reference docs and Draft 2020-12 JSON Schemas are generated solely via `cargo xtask gen-pzc-docs` from authoritative constants and traits in `playless-pzc`, `playless-assets`, `playless-package`, and `PzcModeSchema`. Never maintain parallel hardcoded lists in `xtask`.
- Any AST or wire-format change in `playless-pzc` or `playless-package` must update `schema` generation and pass bidirectional `jsonschema` conformance tests.
- Always query live registries (`crates.io`, `npm`, GitHub Releases, and `action.yml` runtimes) before adding or upgrading crates, tools, or GitHub Actions; never rely on memorized versions, and prefer `node24` or `composite` actions.

## 5. Git & Formatting Discipline
- Preserve LF line endings (`.gitattributes`).
- Format commit messages with **Conventional Commits**: `<type>[optional (<scope>)]: <concise imperative summary>` (omit `(<scope>)` when a commit spans multiple crates or a scope adds no meaningful signal).
- Never run `git commit` or `git push` without explicit user confirmation.

## 6. Verification Gates (Run from Workspace Root)
```bash
# Core workspace tests (excluding GPU-bound headless tests if no adapter)
cargo test --workspace --exclude playless-platform-headless

# Bidirectional JSON Schema conformance (pzc/1, modes, pzp/1)
cargo test -p playless-package --features schema
cargo test -p playless-pzc --features schema
cargo test -p playless-mode-phigros --features "schema,rpe-compat" --test schema_conformance

# WebGPU WASM target check (default features, no schema bloat)
cargo check --target wasm32-unknown-unknown -p playless-platform-web -p playless-pzc

# Reference docs & schema generation
cargo xtask gen-pzc-docs --out target/pzc-docs-generated
```
