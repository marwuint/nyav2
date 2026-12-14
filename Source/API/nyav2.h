#ifndef NYAV2_API_H
#define NYAV2_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Stable C API. Implementation is C++; this header must stay valid C. */

#ifdef __GNUC__
#define NYAV2_API __attribute__((visibility("default")))
#else
#define NYAV2_API
#endif

NYAV2_API char const* nyav2_version(void);

typedef struct NyAv2Encoder NyAv2Encoder;

/* C naming, not the C++ code's. */
/* NOLINTBEGIN(readability-identifier-naming) */
enum NyAv2ChromaFormat {
    NYAV2_CHROMA_400 = 0,
    NYAV2_CHROMA_420 = 1,
    NYAV2_CHROMA_422 = 2,
    NYAV2_CHROMA_444 = 3,
};

/* NOLINTEND(readability-identifier-naming) */

/* What the caller's pictures are. Every picture of a stream has the same. */
typedef struct NyAv2StreamInfo {
    int width;
    int height;
    enum NyAv2ChromaFormat chroma_format;
    /* 8, 10 or 12: the coded bit depth. */
    int bit_depth;
    /* Bytes per input sample: 1 (8-bit input only) or 2 (16-bit little-endian words). */
    int bytes_per_sample;
    unsigned frame_rate_num;
    unsigned frame_rate_den;
    /* Pictures the caller will send, 0 when it does not know. */
    int64_t picture_count;
} NyAv2StreamInfo;

typedef struct NyAv2Packet {
    /* Valid until the next call on the encoder. */
    uint8_t const* data;
    size_t size;
    int64_t decode_order;
    /* Index of the picture in the order the caller sent them. */
    int64_t display_order;
    int key;
} NyAv2Packet;

/*
 * Opens an encoder. `arguments` are nyenc command-line options, e.g.
 * {"--preset", "6", "--crf", "30"}; the size, format, bit depth and frame rate come from `info`.
 * Optional H.273 codes are --color-primaries, --transfer-characteristics and
 * --matrix-coefficients (2 means unspecified). Use --color-range 0 for limited or 1 for full,
 * and --chroma-sample-position 0..5 for 4:2:0 or 0..1 for 4:2:2. Omit unknown values.
 * Options that read or write files are refused. On failure returns a negative value and, when
 * `error` is not NULL, writes a message for the user into it.
 */
NYAV2_API int nyav2_encoder_open(
    NyAv2Encoder** out,
    NyAv2StreamInfo const* info,
    int argument_count,
    char const* const* arguments,
    char* error,
    size_t error_size
);

NYAV2_API void nyav2_encoder_close(NyAv2Encoder** encoder);

/*
 * Queues the next picture in display order. `planes` and `strides` (in bytes) give one entry per
 * plane: Y, U, V, or Y alone at 4:0:0. Blocks while every picture is in the pipeline. Returns 0,
 * or a negative value after `nyav2_encoder_finish`.
 */
NYAV2_API int nyav2_encoder_send_picture(
    NyAv2Encoder* encoder,
    void const* const* planes,
    ptrdiff_t const* strides,
    int force_key
);

/* Ends the stream: every queued picture will be coded. */
NYAV2_API void nyav2_encoder_finish(NyAv2Encoder* encoder);

/*
 * Takes the next packet in decode order. Returns 1 with a packet, 0 when none is ready yet, and
 * -1 after the last packet. Without `wait` it never blocks; with it, it blocks until a packet
 * exists or the finished stream ends.
 */
NYAV2_API int nyav2_encoder_receive_packet(NyAv2Encoder* encoder, NyAv2Packet* packet, int wait);

#ifdef __cplusplus
}
#endif

#endif
