/*
 * playless_video_libav.c — Minimal LGPL dynamic shim for playless Desktop A2 video decoding.
 *
 * Build as a shared library linked dynamically against LGPL-2.1+ FFmpeg (NO --enable-gpl,
 * NO --enable-nonfree). Outputs planar I420 (or NV12) directly without libswscale when possible.
 *
 * License: MPL-2.0
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/pixdesc.h>

#ifdef _WIN32
#define PLV_EXPORT __declspec(dllexport)
#else
#define PLV_EXPORT __attribute__((visibility("default")))
#endif

#define PLV_ABI_VERSION 1u

#define PLV_PIX_I420 0u
#define PLV_PIX_NV12 1u

#define PLV_MATRIX_BT601  0u
#define PLV_MATRIX_BT709  1u
#define PLV_MATRIX_BT2020 2u

#define PLV_RANGE_LIMITED 0u
#define PLV_RANGE_FULL    1u

typedef struct PlvMeta {
    uint32_t width;
    uint32_t height;
    uint32_t color_matrix;
    uint32_t color_range;
    double duration_sec; /* < 0 if unknown */
    double fps;          /* <= 0 if unknown */
} PlvMeta;

typedef struct PlvFrame {
    uint32_t width;
    uint32_t height;
    uint32_t pix_fmt;      /* PLV_PIX_I420 or PLV_PIX_NV12 */
    uint32_t color_matrix; /* PLV_MATRIX_* */
    uint32_t color_range;  /* PLV_RANGE_* */
    uint32_t _pad;
    double pts_sec;
    const uint8_t *plane0;
    const uint8_t *plane1;
    const uint8_t *plane2; /* NULL for NV12 */
    uint32_t stride0;
    uint32_t stride1;
    uint32_t stride2;
} PlvFrame;

typedef struct PlvHandle {
    AVFormatContext *fmt;
    AVCodecContext *dec;
    AVPacket *pkt;
    AVFrame *frame;
    int stream_index;
    AVRational time_base;
    int eof_sent;
} PlvHandle;

static uint32_t map_matrix(enum AVColorSpace cs) {
    switch (cs) {
        case AVCOL_SPC_BT709:
            return PLV_MATRIX_BT709;
        case AVCOL_SPC_BT2020_NCL:
        case AVCOL_SPC_BT2020_CL:
            return PLV_MATRIX_BT2020;
        default:
            return PLV_MATRIX_BT601;
    }
}

static uint32_t map_range(enum AVColorRange r, enum AVPixelFormat pf) {
    if (pf == AV_PIX_FMT_YUVJ420P || r == AVCOL_RANGE_JPEG) {
        return PLV_RANGE_FULL;
    }
    return PLV_RANGE_LIMITED;
}

static void write_err(char *buf, size_t len, const char *msg) {
    if (!buf || len == 0) return;
    snprintf(buf, len, "%s", msg);
}

static void write_av_err(char *buf, size_t len, int errnum) {
    if (!buf || len == 0) return;
    av_strerror(errnum, buf, len);
}

PLV_EXPORT uint32_t plv_abi_version(void) {
    return PLV_ABI_VERSION;
}

PLV_EXPORT void plv_ffmpeg_versions(uint32_t *util_ver, uint32_t *codec_ver, uint32_t *fmt_ver) {
    if (util_ver) *util_ver = avutil_version();
    if (codec_ver) *codec_ver = avcodec_version();
    if (fmt_ver) *fmt_ver = avformat_version();
}

PLV_EXPORT int32_t plv_open(const char *path, PlvHandle **out_handle, PlvMeta *out_meta, char *err, size_t err_len) {
    if (!path || !out_handle || !out_meta) {
        write_err(err, err_len, "null argument");
        return -1;
    }
    *out_handle = NULL;
    memset(out_meta, 0, sizeof(*out_meta));
    out_meta->duration_sec = -1.0;

    PlvHandle *h = (PlvHandle *)calloc(1, sizeof(PlvHandle));
    if (!h) {
        write_err(err, err_len, "out of memory");
        return -1;
    }
    h->stream_index = -1;

    int ret = avformat_open_input(&h->fmt, path, NULL, NULL);
    if (ret < 0) {
        write_av_err(err, err_len, ret);
        free(h);
        return ret;
    }

    ret = avformat_find_stream_info(h->fmt, NULL);
    if (ret < 0) {
        write_av_err(err, err_len, ret);
        avformat_close_input(&h->fmt);
        free(h);
        return ret;
    }

    const AVCodec *codec = NULL;
    int sidx = av_find_best_stream(h->fmt, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
    if (sidx < 0 || !codec) {
        write_err(err, err_len, "no decodable video stream");
        avformat_close_input(&h->fmt);
        free(h);
        return -1;
    }

    AVStream *st = h->fmt->streams[sidx];
    h->stream_index = sidx;
    h->time_base = st->time_base;

    h->dec = avcodec_alloc_context3(codec);
    if (!h->dec) {
        write_err(err, err_len, "avcodec_alloc_context3 failed");
        avformat_close_input(&h->fmt);
        free(h);
        return -1;
    }

    ret = avcodec_parameters_to_context(h->dec, st->codecpar);
    if (ret < 0) {
        write_av_err(err, err_len, ret);
        avcodec_free_context(&h->dec);
        avformat_close_input(&h->fmt);
        free(h);
        return ret;
    }
    h->dec->thread_count = 0; /* auto slice/frame threading */

    ret = avcodec_open2(h->dec, codec, NULL);
    if (ret < 0) {
        write_av_err(err, err_len, ret);
        avcodec_free_context(&h->dec);
        avformat_close_input(&h->fmt);
        free(h);
        return ret;
    }

    h->pkt = av_packet_alloc();
    h->frame = av_frame_alloc();
    if (!h->pkt || !h->frame) {
        write_err(err, err_len, "failed to allocate packet/frame");
        if (h->pkt) av_packet_free(&h->pkt);
        if (h->frame) av_frame_free(&h->frame);
        avcodec_free_context(&h->dec);
        avformat_close_input(&h->fmt);
        free(h);
        return -1;
    }

    out_meta->width = (uint32_t)(h->dec->width > 0 ? h->dec->width : st->codecpar->width);
    out_meta->height = (uint32_t)(h->dec->height > 0 ? h->dec->height : st->codecpar->height);
    out_meta->color_matrix = map_matrix(st->codecpar->color_space);
    out_meta->color_range = map_range(st->codecpar->color_range, h->dec->pix_fmt);
    if (st->duration > 0 && st->duration != AV_NOPTS_VALUE) {
        out_meta->duration_sec = (double)st->duration * av_q2d(st->time_base);
    } else if (h->fmt->duration > 0 && h->fmt->duration != AV_NOPTS_VALUE) {
        out_meta->duration_sec = (double)h->fmt->duration / (double)AV_TIME_BASE;
    }
    if (st->avg_frame_rate.num > 0 && st->avg_frame_rate.den > 0) {
        out_meta->fps = av_q2d(st->avg_frame_rate);
    } else if (st->r_frame_rate.num > 0 && st->r_frame_rate.den > 0) {
        out_meta->fps = av_q2d(st->r_frame_rate);
    }

    *out_handle = h;
    return 0;
}

PLV_EXPORT int32_t plv_seek(PlvHandle *h, double sec) {
    if (!h || !h->fmt || !h->dec) return -1;
    if (sec < 0.0) sec = 0.0;
    int64_t ts = (int64_t)(sec / av_q2d(h->time_base));
    int ret = av_seek_frame(h->fmt, h->stream_index, ts, AVSEEK_FLAG_BACKWARD);
    if (ret < 0) {
        ret = av_seek_frame(h->fmt, h->stream_index, ts, 0);
    }
    avcodec_flush_buffers(h->dec);
    av_packet_unref(h->pkt);
    h->eof_sent = 0;
    return ret;
}

/* Returns: 1 = frame decoded, 0 = EOF, <0 = error. */
PLV_EXPORT int32_t plv_read_frame(PlvHandle *h, PlvFrame *out) {
    if (!h || !out) return -1;
    memset(out, 0, sizeof(*out));

    for (;;) {
        int r = avcodec_receive_frame(h->dec, h->frame);
        if (r == 0) {
            enum AVPixelFormat pf = (enum AVPixelFormat)h->frame->format;
            if (pf == AV_PIX_FMT_NV12) {
                out->pix_fmt = PLV_PIX_NV12;
                out->plane0 = h->frame->data[0];
                out->plane1 = h->frame->data[1];
                out->plane2 = NULL;
                out->stride0 = (uint32_t)h->frame->linesize[0];
                out->stride1 = (uint32_t)h->frame->linesize[1];
                out->stride2 = 0;
            } else if (pf == AV_PIX_FMT_YUV420P || pf == AV_PIX_FMT_YUVJ420P) {
                out->pix_fmt = PLV_PIX_I420;
                out->plane0 = h->frame->data[0];
                out->plane1 = h->frame->data[1];
                out->plane2 = h->frame->data[2];
                out->stride0 = (uint32_t)h->frame->linesize[0];
                out->stride1 = (uint32_t)h->frame->linesize[1];
                out->stride2 = (uint32_t)h->frame->linesize[2];
            } else {
                /* Unsupported pixel format; skip frame cleanly. */
                av_frame_unref(h->frame);
                continue;
            }
            out->width = (uint32_t)h->frame->width;
            out->height = (uint32_t)h->frame->height;
            out->color_matrix = map_matrix(h->frame->colorspace);
            out->color_range = map_range(h->frame->color_range, pf);
            int64_t best_ts = h->frame->best_effort_timestamp;
            if (best_ts == AV_NOPTS_VALUE) best_ts = h->frame->pts;
            out->pts_sec = (best_ts != AV_NOPTS_VALUE) ? (double)best_ts * av_q2d(h->time_base) : 0.0;
            return 1;
        }
        if (r == AVERROR_EOF) {
            return 0;
        }
        if (r != AVERROR(EAGAIN)) {
            return r;
        }

        if (h->eof_sent) {
            return 0;
        }

        int read_ret = av_read_frame(h->fmt, h->pkt);
        if (read_ret == AVERROR_EOF) {
            h->eof_sent = 1;
            avcodec_send_packet(h->dec, NULL);
            continue;
        }
        if (read_ret < 0) {
            return read_ret;
        }
        if (h->pkt->stream_index != h->stream_index) {
            av_packet_unref(h->pkt);
            continue;
        }
        int send_ret = avcodec_send_packet(h->dec, h->pkt);
        av_packet_unref(h->pkt);
        if (send_ret < 0 && send_ret != AVERROR(EAGAIN)) {
            return send_ret;
        }
    }
}

PLV_EXPORT void plv_close(PlvHandle *h) {
    if (!h) return;
    if (h->pkt) av_packet_free(&h->pkt);
    if (h->frame) av_frame_free(&h->frame);
    if (h->dec) avcodec_free_context(&h->dec);
    if (h->fmt) avformat_close_input(&h->fmt);
    free(h);
}
