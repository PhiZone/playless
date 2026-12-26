# PZC/1 Chart Format Overview

**PhiZone Chart (`pzc/1`)** is a mode-extensible, declarative chart format designed for deterministic rhythm gameplay, visual effects, and programmatic scene inspection and mutation.

> For the complete specification, tutorials, mode extensions, and auto-generated schema reference, see the standalone documentation site: **[PhiZone/pzc-docs](https://github.com/PhiZone/pzc-docs)**.

## Artifact Formats

| Extension | Role |
| :--- | :--- |
| `.pzc.json` | Canonical declarative chart document parsed and compiled by `playless-pzc` |
| `.pzp` | Single-file ZIP64 distribution container (`playless-package`) bundling `manifest.json`, one or more `.pzc.json` charts, media/shader assets, and BLAKE3 integrity hashes |
| `.pzr` | Deterministic input and telemetry replay file (`playless-gameplay`) bound to a chart content hash |

## Versioning & Multi-Mode Model

`pzc/1` separates base format compatibility from mode-specific chart evolution using three orthogonal fields:

```json
{
  "format": "pzc/1",
  "mode": "phigros/1",
  "requires": ["phigros.customHitRegion"]
}
```

- **`format`** (`"pzc/<major>"`): Shared core specification version (timing, channels, expressions, scene graph, geometry, events, rules). Independent of individual game modes.
- **`mode`** (`"<mode_id>/<major>"`): Mode-specific chart schema version registered via `playless_pzc::PzcModeSchema` (for example `phigros/1`). A breaking schema change in one mode increments only that mode's major number without affecting `pzc/1` or other modes.
- **`requires`** *(optional)*: Opt-in capability identifiers for backwards-compatible extensions within a mode major version. Unknown capabilities fail cleanly at load time.

## Minimal Valid Chart (`phigros/1`)

```json
{
  "format": "pzc/1",
  "mode": "phigros/1",
  "music": "song",
  "assets": {
    "song": { "kind": "audio", "path": "audio/song.ogg" }
  },
  "timing": {
    "tempo": 120
  },
  "nodes": [
    {
      "id": "line_0",
      "kind": "group",
      "transform": { "position": [0, -200] },
      "children": [
        {
          "id": "note_0",
          "kind": "note",
          "type": "tap",
          "at": { "beat": 4 },
          "transform": { "position": [0, 0] }
        }
      ]
    }
  ]
}
```

## Tooling & Schema Generation

Validate, pack, or migrate charts using `playless-cli`:

```bash
cargo run --release -p playless-cli -- check-chart chart.pzc.json
cargo run --release -p playless-cli -- pack --chart chart.pzc.json --out chart.pzp
cargo run --release -p playless-cli -- migrate-rpe --chart legacy.pez --pzp chart.pzp
```

Auto-generate the VitePress reference pages and JSON Schema directly from the Rust source of truth:

```bash
cargo xtask gen-pzc-docs --out target/pzc-docs-generated
```
