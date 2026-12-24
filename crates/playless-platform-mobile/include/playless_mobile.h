#ifndef PLAYLESS_MOBILE_H
#define PLAYLESS_MOBILE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PlaylessMobileEngine PlaylessMobileEngine;

enum PlaylessTouchPhase {
    PLAYLESS_TOUCH_DOWN = 0,
    PLAYLESS_TOUCH_MOVE = 1,
    PLAYLESS_TOUCH_UP = 2,
    PLAYLESS_TOUCH_CANCEL = 3,
};

enum PlaylessAction {
    PLAYLESS_ACTION_TOGGLE = 0,
    PLAYLESS_ACTION_PLAY = 1,
    PLAYLESS_ACTION_PAUSE = 2,
    PLAYLESS_ACTION_RESUME = 3,
    PLAYLESS_ACTION_RETRY = 4,
    PLAYLESS_ACTION_EXIT = 5,
};

enum PlaylessAspectMode {
    PLAYLESS_ASPECT_FILL = 0,
    PLAYLESS_ASPECT_16_9 = 1,
    PLAYLESS_ASPECT_3_2 = 2,
    PLAYLESS_ASPECT_4_3 = 3,
    PLAYLESS_ASPECT_1_1 = 4,
};

enum PlaylessSessionPhase {
    PLAYLESS_PHASE_READY = 0,
    PLAYLESS_PHASE_PLAYING = 1,
    PLAYLESS_PHASE_PAUSED = 2,
    PLAYLESS_PHASE_COUNTDOWN = 3,
    PLAYLESS_PHASE_FINISHED = 4,
};

enum PlaylessUiTheme {
    PLAYLESS_THEME_NOCTURNE = 0,
    PLAYLESS_THEME_PROTOCOL = 1,
};

enum PlaylessHitsoundMode {
    PLAYLESS_HITSOUND_OFF = 0,
    PLAYLESS_HITSOUND_AUTOPLAY_ONLY = 1,
    PLAYLESS_HITSOUND_ON = 2,
};

typedef struct PlaylessTouchEvent {
    uint64_t pointer_id;
    uint32_t phase;
    float x_px;
    float y_px;
    int64_t event_time_ns;
    int64_t now_ns;
} PlaylessTouchEvent;

typedef struct PlaylessConfig {
    bool autoplay;
    bool practice;
    bool challenge_mode;
    bool overlay_enabled;
    bool fc_ap_indicator;
    bool simultaneous_note_hint;
    bool hide_score_subline;
    uint8_t flip_mask;
    uint32_t aspect_mode;
    uint32_t ui_theme;
    double rate;
    float bg_blur;
    float bg_luminance;
    float note_scale;
    float line_thickness;
    float input_offset_ms;
    float visual_offset_ms;
    float dpi;
    uint32_t hitsound_mode;
    float hitsound_volume;
    float music_volume;
} PlaylessConfig;

typedef struct PlaylessTelemetry {
    uint32_t phase;
    uint32_t score;
    uint32_t display_score;
    uint32_t combo;
    uint32_t max_combo;
    uint32_t perfect;
    uint32_t good;
    uint32_t bad;
    uint32_t miss;
    double media_ms;
    double transport_ms;
    double duration_ms;
    double beat;
    double bpm;
    double accuracy;
    double std_dev_ms;
    double rate;
    bool playing;
    bool can_seek;
    bool is_dragging;
    bool finished;
    bool exit_requested;
} PlaylessTelemetry;

PlaylessConfig playless_mobile_default_config(void);
PlaylessMobileEngine *playless_mobile_create(void);
void playless_mobile_destroy(PlaylessMobileEngine *engine);

int32_t playless_mobile_attach_metal_layer(
    PlaylessMobileEngine *engine,
    void *ca_metal_layer,
    uint32_t width,
    uint32_t height,
    float scale_factor
);

int32_t playless_mobile_attach_android_window(
    PlaylessMobileEngine *engine,
    void *a_native_window,
    uint32_t width,
    uint32_t height,
    float scale_factor
);

int32_t playless_mobile_detach_surface(PlaylessMobileEngine *engine);

int32_t playless_mobile_resize(
    PlaylessMobileEngine *engine,
    uint32_t width,
    uint32_t height,
    float scale_factor,
    float safe_top,
    float safe_right,
    float safe_bottom,
    float safe_left
);

int32_t playless_mobile_load_sample_chart(PlaylessMobileEngine *engine);
int32_t playless_mobile_load_pez_bytes(
    PlaylessMobileEngine *engine,
    const uint8_t *data,
    size_t len
);
int32_t playless_mobile_load_respack_bytes(
    PlaylessMobileEngine *engine,
    const uint8_t *data,
    size_t len
);
int32_t playless_mobile_reset_respack(PlaylessMobileEngine *engine);

int32_t playless_mobile_set_config(
    PlaylessMobileEngine *engine,
    const PlaylessConfig *config
);

int32_t playless_mobile_command(PlaylessMobileEngine *engine, uint32_t action);
int32_t playless_mobile_seek_ms(PlaylessMobileEngine *engine, double time_ms);
int32_t playless_mobile_on_background(PlaylessMobileEngine *engine);
int32_t playless_mobile_on_foreground(PlaylessMobileEngine *engine);

int32_t playless_mobile_push_touches(
    PlaylessMobileEngine *engine,
    const PlaylessTouchEvent *events,
    size_t count
);

int32_t playless_mobile_tick_and_render(
    PlaylessMobileEngine *engine,
    PlaylessTelemetry *out_telemetry
);

size_t playless_mobile_last_error(
    const PlaylessMobileEngine *engine,
    uint8_t *out_buf,
    size_t buf_len
);

size_t playless_mobile_chart_meta_json(
    const PlaylessMobileEngine *engine,
    uint8_t *out_buf,
    size_t buf_len
);

int32_t playless_mobile_set_video_cache_dir(
    PlaylessMobileEngine *engine,
    const char *path_utf8
);

size_t playless_mobile_video_manifest_json(
    const PlaylessMobileEngine *engine,
    uint8_t *out_buf,
    size_t buf_len
);

size_t playless_mobile_video_sync_state_json(
    const PlaylessMobileEngine *engine,
    uint8_t *out_buf,
    size_t buf_len
);

int32_t playless_mobile_video_set_metadata(
    PlaylessMobileEngine *engine,
    uint64_t generation,
    uint32_t index,
    uint32_t width,
    uint32_t height,
    double duration_ms,
    bool ready
);

int32_t playless_mobile_video_push_nv12(
    PlaylessMobileEngine *engine,
    uint64_t generation,
    uint32_t index,
    uint32_t width,
    uint32_t height,
    uint32_t color_matrix,
    uint32_t color_range,
    const uint8_t *y_ptr,
    size_t y_len,
    uint32_t y_stride,
    const uint8_t *uv_ptr,
    size_t uv_len,
    uint32_t uv_stride
);

int32_t playless_mobile_video_push_i420(
    PlaylessMobileEngine *engine,
    uint64_t generation,
    uint32_t index,
    uint32_t width,
    uint32_t height,
    uint32_t color_matrix,
    uint32_t color_range,
    const uint8_t *y_ptr,
    size_t y_len,
    uint32_t y_stride,
    const uint8_t *u_ptr,
    size_t u_len,
    uint32_t u_stride,
    const uint8_t *v_ptr,
    size_t v_len,
    uint32_t v_stride
);

int32_t playless_mobile_video_push_rgba(
    PlaylessMobileEngine *engine,
    uint64_t generation,
    uint32_t index,
    uint32_t width,
    uint32_t height,
    uint32_t bytes_per_row,
    const uint8_t *rgba_ptr,
    size_t rgba_len
);

int32_t playless_mobile_set_audio_latency_ms(
    PlaylessMobileEngine *engine,
    float latency_ms
);

int32_t playless_mobile_set_display_latency_ms(
    PlaylessMobileEngine *engine,
    float latency_ms
);

size_t playless_mobile_recorded_event_count(const PlaylessMobileEngine *engine);
size_t playless_mobile_export_replay_bytes(
    const PlaylessMobileEngine *engine,
    uint8_t *out_buf,
    size_t buf_len
);

size_t playless_mobile_build_info(uint8_t *out_buf, size_t buf_len);
bool playless_mobile_is_dev_build(void);

#ifdef __cplusplus
}
#endif

#endif /* PLAYLESS_MOBILE_H */
