# `playless_video_libav` (Desktop A2 Dynamic LGPL Shim)

`playless-video` with `--features desktop-libav` dynamically loads this shim library at runtime via `libloading`. It never statically links FFmpeg into `playless` (`MPL-2.0`), avoiding LGPL-2.1 §6 object-file relinking obligations and requiring no FFmpeg headers to compile Rust crates.

## LGPL-2.1+ Compliance Requirements
- Build FFmpeg **dynamically** (`--enable-shared --disable-static`) **without** `--enable-gpl` or `--enable-nonfree`.
- Ship the LGPL-2.1 license text, copyright notices, FFmpeg source link/build recipe, and keep `avutil` / `avcodec` / `avformat` replaceable shared libraries alongside `playless_video_libav.{dll,dylib,so}`.
- Note H.264/HEVC patent licensing applies separately when distributing software decoder binaries.

## Build Examples
- **Windows (MinGW/MSYS2 or clang, FFmpeg 7.x shared dev SDK):**
  `gcc -O2 -shared -o playless_video_libav.dll playless_video_libav.c -I<ffmpeg>/include -L<ffmpeg>/lib -lavformat -lavcodec -lavutil`
- **Linux:**
  `cc -O2 -shared -fPIC -o libplayless_video_libav.so playless_video_libav.c $(pkg-config --cflags --libs libavformat libavcodec libavutil)`
- **macOS:**
  `clang -O2 -dynamiclib -o libplayless_video_libav.dylib playless_video_libav.c $(pkg-config --cflags --libs libavformat libavcodec libavutil)`

## Runtime Lookup Order
1. `$PLAYLESS_FFMPEG_DIR/<libname>`
2. `<exe_dir>/lib/<libname>` and `<exe_dir>/<libname>`
3. OS default shared library loader path

If the library is absent or reports an incompatible ABI version, Desktop playback logs a warning and continues without video.
