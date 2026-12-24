// Checks prediction timing, synchronization, callback cancellation and stream lifetime.
// Usage: speech-api-check turn MODEL.gguf [--device NAME]
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "speech-api-check.h"

typedef struct {
    speech_turn_frame first[3];
    int count, stop;
} Predictions;

static int collect_turn(const speech_turn_frame * f, void * user) {
    Predictions * p = (Predictions *) user;
    if (p->count < 3) p->first[p->count] = *f;
    return ++p->count == p->stop;
}

static int same(const speech_turn_frame * a, const speech_turn_frame * b, double time) {
    if (fabs(a->time_sec - time) > 1e-9 || a->time_sec != b->time_sec) return 0;
    for (int s = 0; s < 2; ++s) {
        if (a->p_now[s] != b->p_now[s] || a->p_future[s] != b->p_future[s] || a->vad[s] != b->vad[s]) return 0;
        for (int i = 0; i < 4; ++i) {
            float bin = a->p_bins[s][i];
            if (bin != b->p_bins[s][i] || bin < 0 || bin > 1.00001f) return 0;
        }
        if (a->p_bins_now[s] != (a->p_bins[s][0] + a->p_bins[s][1]) * 0.5f ||
            a->p_bins_future[s] != (a->p_bins[s][2] + a->p_bins[s][3]) * 0.5f) return 0;
    }
    return 1;
}

int check_turn(int argc, char ** argv) {
    if (argc != 1 && (argc != 3 || strcmp(argv[1], "--device"))) return 2;
    speech_load_params * params = NULL;
    speech_model * model = NULL;
    speech_request * r = NULL;
    if (speech_load_params_new(&params) != SPEECH_OK ||
        (argc == 3 && speech_load_params_set_device(params, argv[2]) != SPEECH_OK) ||
        speech_model_load(argv[0], params, &model) != SPEECH_OK || speech_request_new(model, &r) != SPEECH_OK) return fail("load VAP");
    speech_load_params_free(params);
    float a[4096], b[4096];
    for (int i = 0; i < 4096; ++i) {
        a[i] = 0.1f * sinf(i * 0.2f);
        b[i] = i < 1500 ? 0 : 0.15f * cosf(i * 0.09f);
    }
    Predictions whole = {0}, pieces = {0}, stop = {0};
    stop.stop = 2;
    speech_turn * t = NULL;
    if (speech_turn_start(r, collect_turn, &whole, &t) != SPEECH_OK || speech_turn_push(t, a, b, 4096) != SPEECH_OK ||
        speech_turn_end(t) != SPEECH_OK || whole.count != 3 ||
        speech_turn_push(t, a, b, 1) != SPEECH_ERROR_INVALID_ARGUMENT) return fail("whole recording and partial frame");
    speech_turn_free(t);
    if (speech_turn_start(r, collect_turn, &pieces, &t) != SPEECH_OK || speech_turn_push(t, NULL, NULL, 0) != SPEECH_OK ||
        speech_turn_push(t, a, b, 1279) != SPEECH_OK || pieces.count ||
        speech_turn_push(t, a + 1279, b + 1279, 1) != SPEECH_OK || pieces.count != 1 ||
        speech_turn_push(t, a + 1280, b + 1280, 2816) != SPEECH_OK || pieces.count != 3 || speech_turn_end(t) != SPEECH_OK)
        return fail("split frames");
    speech_turn_free(t);
    for (int i = 0; i < 3; ++i) {
        if (!same(&whole.first[i], &pieces.first[i], 0.08 * (i + 1))) return fail("predictions changed with push size");
    }
    if (speech_turn_start(r, collect_turn, &stop, &t) != SPEECH_OK || speech_turn_push(t, a, b, 4096) != SPEECH_CANCELLED ||
        stop.count != 2 || speech_turn_end(t) != SPEECH_ERROR_INVALID_ARGUMENT) return fail("callback stop");
    speech_turn_free(t);
    if (speech_turn_start(r, collect_turn, &stop, &t) != SPEECH_OK) return fail("start");
    if (speech_turn_push(t, a, b, (size_t) -1) != SPEECH_ERROR_INVALID_ARGUMENT) return fail("invalid channel length");
    speech_turn_free(t);
    if (speech_turn_start(r, collect_turn, &stop, &t) != SPEECH_OK) return fail("start after invalid length");
    speech_request_free(r);
    b[3000] = NAN;
    if (speech_turn_push(t, a, b, 4096) != SPEECH_ERROR_INVALID_ARGUMENT || stop.count != 2) return fail("non-finite second channel");
    speech_turn_free(t);
    speech_model_free(model);
    puts("turn taking: aligned, identical across chunk sizes, stopped on request and rejected non-finite audio");
    return 0;
}
