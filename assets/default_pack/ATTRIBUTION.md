# Default Phigros Resource Pack Attribution

The default note textures, judge line, hit effects, hitsounds, grade badges and results audio in `assets/default_pack/` come from [PhiZone/player](https://github.com/PhiZone/player), licensed under the [Mozilla Public License 2.0](https://github.com/PhiZone/player/blob/3ec848f9321a6c7696f0f148b1eb0bfddb424c90/LICENSE).

## Included Assets

| Local Path | Upstream Source (`PhiZone/player`) | Specifications |
|---|---|---|
| `notes/Tap.png` | `static/game/notes/Tap.png` | `1000 x 167` PNG (`63,380` bytes) |
| `notes/TapHL.png` | `static/game/notes/TapHL.png` | `1300 x 400` PNG (`122,895` bytes) |
| `notes/Drag.png` | `static/game/notes/Drag.png` | `1000 x 117` PNG (`37,102` bytes) |
| `notes/DragHL.png` | `static/game/notes/DragHL.png` | `1300 x 350` PNG (`89,668` bytes) |
| `notes/Flick.png` | `static/game/notes/Flick.png` | `1000 x 238` PNG (`65,768` bytes) |
| `notes/FlickHL.png` | `static/game/notes/FlickHL.png` | `1300 x 538` PNG (`198,186` bytes) |
| `notes/HoldHead.png` | `static/game/notes/HoldHead.png` | `1000 x 50` PNG (`32,469` bytes) |
| `notes/HoldHeadHL.png` | `static/game/notes/HoldHeadHL.png` | `1300 x 200` PNG (`88,905` bytes) |
| `notes/HoldBody.png` | `static/game/notes/HoldBody.png` | `1000 x 900` PNG (`396,394` bytes) |
| `notes/HoldBodyHL.png` | `static/game/notes/HoldBodyHL.png` | `1300 x 900` PNG (`468,636` bytes) |
| `notes/HoldTail.png` | `static/game/notes/HoldTail.png` | `1000 x 50` PNG (`15,088` bytes) |
| `notes/HoldTailHL.png` | `static/game/notes/HoldTailHL.png` | `1300 x 200` PNG (`21,417` bytes) |
| `HitEffects.png` | `static/game/HitEffects.png` | `3000 x 3027` PNG (`8x8 = 64` frames of `375 x 378`, `2,230,884` bytes) |
| `line.png` | `static/game/line.png` | `4000 x 5` PNG (`225` bytes) |
| `hitsounds/Tap.wav` | `static/game/hitsounds/Tap.wav` | `42,958` bytes |
| `hitsounds/Drag.wav` | `static/game/hitsounds/Drag.wav` | `88,250` bytes |
| `hitsounds/Flick.wav` | `static/game/hitsounds/Flick.wav` | `63,994` bytes |
| `ending/{Phi,V-FC,V,S,A,B,C,F}.png` | `static/game/grades/{Phi,V-FC,V,S,A,B,C,F}.png` | Original grade images |
| `ending/LevelOver{0,1,2,3,4}.ogg` | `static/game/ending/LevelOver{0,1,2,3,4}.wav` | Transcoded to Ogg Vorbis. Each track loops every 64 beats at 140 BPM. |
| `fonts/Outfit.ttf` | `static/fonts/Outfit/Outfit.ttf` | TrueType font (`55,132` bytes, `wght=400` static instance, SIL OFL 1.1) |
| `fonts/OFL.txt` | `static/fonts/Outfit/OFL.txt` | SIL Open Font License 1.1 |
| `fonts/NotoSansSC.ttf` | `static/fonts/NotoSansSC/NotoSansSC.ttf` | TrueType font (`10,560,272` bytes, static `wght=400` instance derived from the upstream `wght 100–900` variable font, SIL OFL 1.1) |
| `fonts/OFL-NotoSansSC.txt` | `static/fonts/NotoSansSC/OFL.txt` | SIL Open Font License 1.1 |

## Additional Embedded UI Fonts (SIL OFL 1.1)

| Local Path | Upstream Source | Specifications |
|---|---|---|
| `fonts/PlusJakartaSans-Medium.ttf` | [Plus Jakarta Sans](https://github.com/tokotype/PlusJakartaSans) (`google/fonts`) | `wght=500` static instance (`Nocturne` UI Latin face, SIL OFL 1.1) |
| `fonts/OFL-PlusJakartaSans.txt` | Upstream `OFL.txt` | SIL Open Font License 1.1 |
| `fonts/PlaylessProtocolDisplay.ttf` | [Saira](https://github.com/Omnibus-Type/Saira) (`nearcards-ui` / `Omnibus-Type`) | `wght=800, wdth=104` static instance (`Protocol` UI Display face, SIL OFL 1.1) |
| `fonts/PlaylessProtocolBody.ttf` | [Saira](https://github.com/Omnibus-Type/Saira) (`nearcards-ui` / `Omnibus-Type`) | `wght=600, wdth=104` static instance (`Protocol` UI Body face, SIL OFL 1.1) |
| `fonts/OFL-Saira.txt` | Upstream `OFL.txt` | SIL Open Font License 1.1 |
| `fonts/UnboundedSans-Regular.otf` | [Unbounded Sans (无界黑)](https://github.com/NightFurySL2001/unbounded-sans) (`nearcards-ui`) | OpenType CFF display CJK face (`Protocol` UI Display CJK fallback, SIL OFL 1.1) |
| `fonts/OFL-UnboundedSans.txt` | Upstream `OFL.txt` | SIL Open Font License 1.1 |
| `fonts/NotoSansSC-Bold.ttf` | [Noto Sans SC](https://github.com/notofonts/noto-cjk) (`google/fonts`) | `wght=700` static instance (`Protocol` UI Bold CJK/Kana/Hangul fallback, SIL OFL 1.1) |
