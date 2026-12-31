/*
 * The recognitions of audio given a piece at a time, part of speech-api-check's transcribe mode for a model that takes
 * chunk_size_ms. Each dump's audio, with the options its recognition asks for, is pushed in pieces of one sample, 10
 * ms, 0.37 s and of random sizes from a fixed seed, and whole, and must give, once ended, the result that
 * speech_transcribe() gives for the same audio and options with chunk_size_ms set to the chunk the transcription
 * streamed in: the text, the stop, the languages and the tokens and segments with their times, exactly. Every text read
 * after a push must be a prefix of the next and of the result's text, and, before the end, the text must hold the
 * tokens the reference ends well before the audio's end, so that it settles as the audio arrives, but for a beam search
 * with beam_size, whose text settles only where its hypotheses come to agree. The time from the end of a token's audio
 * to its settled text, in audio pushed, is printed for pieces of 10 ms. Once per model: the shortest dump in every
 * chunk the model takes, two transcriptions on one model pushed in turn with a request between their pushes, audio at
 * three times the model's rate against a request of the same audio, keywords for a model that takes them, whose texts
 * grow by prefixes to the request's text with the same keywords, and what a transcription refuses.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "speech-api-check.h"
#include "speech.h"

static const char * const PIECES[] = {"1 sample", "10 ms", "0.37 s", "random sizes", "the whole audio"};
#define N_PIECES 5

/** The size of the next piece of audio at `rate` of the kind PIECES[kind] names, drawing from `seed` for random sizes. */
static size_t piece(int kind, int rate, size_t n, uint32_t * seed) {
    switch (kind) {
        case 0: return 1;
        case 1: return (size_t) rate / 100;
        case 2: return (size_t) rate * 37 / 100;
        case 3:
            *seed = *seed * 1664525u + 1013904223u;
            return 1 + (size_t) (*seed >> 8) % ((size_t) rate / 5);
        default: return n;
    }
}

/** The options of `asked` set on `r`, chunk_size_ms where it is above 0. */
static speech_status set_asked(speech_request * r, const StreamAsked * asked) {
    speech_status s = SPEECH_OK;
    if (asked->timestamps) s = speech_request_set_bool(r, SPEECH_OPT_TIMESTAMPS, 1);
    if (s == SPEECH_OK && asked->language) s = speech_request_set_string(r, SPEECH_OPT_LANGUAGE, asked->language);
    if (s == SPEECH_OK && asked->transcript_mode) s = speech_request_set_string(r, SPEECH_OPT_TRANSCRIPT_MODE, asked->transcript_mode);
    if (s == SPEECH_OK && asked->voice) s = speech_request_set_string(r, SPEECH_OPT_VOICE, asked->voice);
    if (s == SPEECH_OK && asked->chunk_size_ms > 0) s = speech_request_set_int(r, SPEECH_OPT_CHUNK_SIZE_MS, asked->chunk_size_ms);
    if (s == SPEECH_OK && asked->right_context_ms) s = speech_request_set_int(r, SPEECH_OPT_RIGHT_CONTEXT_MS, *asked->right_context_ms);
    if (s == SPEECH_OK && asked->keywords) s = speech_request_set_string(r, SPEECH_OPT_KEYWORDS, asked->keywords);
    if (s == SPEECH_OK && asked->keywords_alpha > 0) s = speech_request_set_float(r, SPEECH_OPT_KEYWORDS_ALPHA, asked->keywords_alpha);
    if (s == SPEECH_OK && asked->unguarded) s = speech_request_set_bool(r, SPEECH_OPT_KEYWORDS_GUARD, 0);
    if (s == SPEECH_OK && asked->decoding) s = speech_request_set_string(r, SPEECH_OPT_DECODING, asked->decoding);
    return s;
}

/** Appends `text` to the string at `out`, which grows as needed. */
static void append(char ** out, size_t * length, const char * text) {
    const size_t more = strlen(text);
    *out = (char *) realloc(*out, *length + more + 1);
    memcpy(*out + *length, text, more + 1);
    *length += more;
}

/**
 * A result written out whole, which the caller frees: its stop, text, languages, and each token and segment with its
 * times to the last bit, one a line.
 */
static char * written(const speech_result * result) {
    char * out = NULL, line[256];
    size_t length = 0;
    append(&out, &length, "stop ");
    append(&out, &length, speech_stop_name(speech_result_stop(result)));
    append(&out, &length, "\ntext ");
    append(&out, &length, speech_result_text(result));
    append(&out, &length, "\nlanguages");
    for (size_t i = 0; i < speech_result_language_count(result); i++) {
        append(&out, &length, " ");
        append(&out, &length, speech_result_language(result, i));
    }
    for (int kind = 0; kind < 2; kind++) {
        const size_t count = kind ? speech_result_segment_count(result) : speech_result_token_count(result);
        for (size_t i = 0; i < count; i++) {
            double start = 0, end = 0;
            const char * text = NULL;
            if ((kind ? speech_result_segment(result, i, &start, &end, &text) : speech_result_token(result, i, &start, &end, &text)) != SPEECH_OK) {
                free(out);
                return NULL;
            }
            snprintf(line, sizeof line, "\n%s %.17g %.17g ", kind ? "segment" : "token", start, end);
            append(&out, &length, line);
            append(&out, &length, text);
        }
    }
    return out;
}

/** speech_transcribe() of the audio with `asked`: the result written out, or NULL with the status in `status`. */
static char * request_result(speech_model * model, const float * samples, size_t n, int rate, const StreamAsked * asked, speech_status * status) {
    speech_request * r = NULL;
    char * out = NULL;
    *status = speech_request_new(model, &r);
    if (*status == SPEECH_OK) *status = speech_request_set_audio(r, samples, n, rate);
    if (*status == SPEECH_OK) *status = set_asked(r, asked);
    if (*status == SPEECH_OK) *status = speech_transcribe(r);
    if (*status == SPEECH_OK) out = written(speech_request_result(r));
    speech_request_free(r);
    return out;
}

/** How a transcription's text grew: the samples pushed at each growth and the length of the text then. */
typedef struct {
    size_t count, capacity;
    size_t * pushed, * length;
    /** The length of the text after the last push, before the end. */
    size_t before_end;
} Growth;

static void grew(Growth * g, size_t pushed, size_t length) {
    if (g->count == g->capacity) {
        g->capacity = g->capacity ? 2 * g->capacity : 64;
        g->pushed = (size_t *) realloc(g->pushed, g->capacity * sizeof(size_t));
        g->length = (size_t *) realloc(g->length, g->capacity * sizeof(size_t));
    }
    g->pushed[g->count] = pushed;
    g->length[g->count] = length;
    g->count++;
}

/**
 * Starts a transcription with `asked` and pushes the audio in pieces of `kind`, checking after each push that the text
 * before it is a prefix of the text after it, recording its growth in `growth` where it is not NULL; returns the status
 * of the end, the result written out in `found`, and in `prefixes` whether the texts grew by prefixes to the result's.
 */
static speech_status push_all(speech_model * model, const float * samples, size_t n, int rate, const StreamAsked * asked, int kind, char ** found,
                              int * prefixes, Growth * growth) {
    speech_request * r = NULL;
    speech_transcription * t = NULL;
    *found = NULL;
    *prefixes = 1;
    speech_status s = speech_request_new(model, &r);
    if (s == SPEECH_OK) s = set_asked(r, asked);
    if (s == SPEECH_OK) s = speech_transcription_start(r, rate, &t);
    speech_request_free(r);
    if (s != SPEECH_OK) return s;
    char * before = (char *) calloc(1, 1);
    uint32_t seed = 12345;
    for (size_t at = 0; at < n && s == SPEECH_OK;) {
        size_t m = piece(kind, rate, n, &seed);
        if (m > n - at) m = n - at;
        s = speech_transcription_push(t, samples + at, m);
        at += m;
        const char * text = speech_transcription_text(t);
        if (strncmp(text, before, strlen(before)) != 0) *prefixes = 0;
        if (strlen(text) != strlen(before)) {
            if (growth) grew(growth, at, strlen(text));
            free(before);
            before = (char *) malloc(strlen(text) + 1);
            strcpy(before, text);
        }
    }
    if (growth) growth->before_end = strlen(before);
    if (s == SPEECH_OK) s = speech_transcription_end(t);
    if (s == SPEECH_OK) {
        const speech_result * result = speech_transcription_result(t);
        const char * text = speech_transcription_text(t);
        if (!result || strncmp(text, before, strlen(before)) != 0 || strcmp(text, speech_result_text(result)) != 0) *prefixes = 0;
        if (result) *found = written(result);
    }
    free(before);
    speech_transcription_free(t);
    return s;
}

/**
 * The bytes of the result's text that the tokens ending before `seconds` make, less the last of them, which a text that
 * settles may hold back while what follows it may still change it.
 */
static size_t text_before(const char * found, double seconds) {
    size_t bytes = 0, last = 0;
    for (const char * line = strstr(found, "\ntoken "); line; line = strstr(line + 1, "\ntoken ")) {
        char * after = NULL;
        strtod(line + 7, &after);
        const double end = strtod(after, &after);
        const char * text = after + 1, * next = strchr(text, '\n');
        const size_t length = next ? (size_t) (next - text) : strlen(text);
        if (end >= seconds) break;
        last = length;
        bytes += length;
    }
    return bytes - last;
}

/** The milliseconds of audio a model streams in: its chunk and, for Haas-ja-v1.5, the right context it waits for. */
static int lag_ms(const speech_model_info * info, const StreamAsked * asked) {
    int64_t chunk = asked->chunk_size_ms, right = asked->right_context_ms ? *asked->right_context_ms : 0;
    if (!chunk && speech_model_info_option_has_default(info, SPEECH_OPT_CHUNK_SIZE_MS)) {
        speech_model_info_option_default_int(info, SPEECH_OPT_CHUNK_SIZE_MS, &chunk);
    }
    if (!strcmp(speech_model_info_architecture(info), "zonos3-small-asr")) return (int) (chunk ? chunk : 2000) + 101;
    if (!chunk) chunk = 160;
    if (!asked->right_context_ms && speech_model_info_takes(info, SPEECH_OPT_RIGHT_CONTEXT_MS)) {
        speech_model_info_option_default_int(info, SPEECH_OPT_RIGHT_CONTEXT_MS, &right);
    }
    return (int) (chunk + right);
}

/**
 * The chunk a transcription streams in where `asked` sets none: the model's default, the only one it takes, or the file's
 * window chunk.
 */
static int stream_chunk(const speech_model_info * info, const StreamAsked * asked) {
    if (asked->chunk_size_ms > 0) return asked->chunk_size_ms;
    int64_t chunk = 0;
    if (speech_model_info_option_has_default(info, SPEECH_OPT_CHUNK_SIZE_MS)) {
        speech_model_info_option_default_int(info, SPEECH_OPT_CHUNK_SIZE_MS, &chunk);
        return (int) chunk;
    }
    double least = 0, most = 0;
    int exclusive = 0;
    speech_model_info_option_range(info, SPEECH_OPT_CHUNK_SIZE_MS, &least, &most, &exclusive);
    if (least == most) return (int) least;
    if (!strcmp(speech_model_info_architecture(info), "zonos3-small-asr")) return 2000;
    const char * keys[] = {"fastconformer.unified.chunk", "fastconformer.frontend.hop_length", "fastconformer.encoder.subsampling_factor"};
    long values[3] = {0, 0, 0};
    for (size_t i = 0; i < speech_model_info_meta_count(info); i++) {
        for (int k = 0; k < 3; k++) {
            if (!strcmp(speech_model_info_meta_key(info, i), keys[k])) values[k] = atol(speech_model_info_meta_value(info, i));
        }
    }
    return (int) (values[0] * values[1] * values[2] * 1000 / speech_model_info_sample_rate(info));
}

/** Whether two transcriptions pushed in turn, with a request of the same audio between their pushes, each give the request's result. */
static int check_two_at_once(speech_model * model, const float * samples, size_t n, int rate, const StreamAsked * asked, const char * want);

int check_transcription_stream(speech_model * model, const float * samples, size_t n, int rate, const char * name, StreamAsked asked) {
    speech_model_info * info = NULL;
    if (speech_model_get_info(model, &info) != SPEECH_OK) return fail("speech_model_get_info");
    // The request of the same audio streams in the chunk the transcription streams in.
    StreamAsked requested = asked;
    requested.chunk_size_ms = stream_chunk(info, &asked);
    const int lag = lag_ms(info, &requested);
    speech_status status;
    char * want = request_result(model, samples, n, rate, &requested, &status);
    if (!want) {
        speech_model_info_free(info);
        return fail("speech_transcribe() of the audio the transcription takes");
    }
    const int searches = speech_model_info_takes(info, SPEECH_OPT_BEAM_SIZE) && !(asked.decoding && !strcmp(asked.decoding, "greedy"));
    int ok = 1;
    for (int kind = 0; kind < N_PIECES; kind++) {
        char * found = NULL;
        int prefixes = 0;
        Growth growth;
        memset(&growth, 0, sizeof growth);
        const double start = now_seconds();
        if (push_all(model, samples, n, rate, &asked, kind, &found, &prefixes, &growth) != SPEECH_OK) {
            ok = fail("a transcription of the audio");
            break;
        }
        const double took = now_seconds() - start, seconds = (double) n / rate;
        const int same = found && !strcmp(found, want);
        // Every token that ends more than the chunk, its right context and half a second before the end of the audio
        // has been decoded before the end, all but the last of them settled.
        const size_t settled = searches ? 0 : text_before(want, seconds - lag / 1000.0 - 0.5);
        const size_t whole = strlen(strstr(want, "\ntext ") + 6) - strlen(strstr(want, "\nlanguages"));
        const int early = kind == N_PIECES - 1 || growth.before_end >= settled;
        printf("  %s, chunk %d ms, pieces of %s: %.2f s in %.3f s, result %s, texts %s, %zu of %zu bytes settled before the end (%zu due)\n", name,
               requested.chunk_size_ms, PIECES[kind], seconds, took, same ? "equal to the request's" : "DIFFERS",
               prefixes ? "grow by prefixes" : "DO NOT grow by prefixes", growth.before_end, whole, settled);
        if (!same) printf("    got\n%s\n    want\n%s\n", found ? found : "(none)", want);
        if (kind == 1 && growth.count > 0) {
            // How long after the end of its audio each token's text settled, in audio pushed: the tokens of the request's
            // result whose text the growth first holds.
            double lags[4096];
            size_t count = 0, bytes = 0, g = 0;
            for (const char * line = strstr(want, "\ntoken "); line && count < 4096; line = strstr(line + 1, "\ntoken ")) {
                char * after = NULL;
                strtod(line + 7, &after);
                const double end = strtod(after, &after);
                const char * text = after + 1, * next = strchr(text, '\n');
                bytes += next ? (size_t) (next - text) : strlen(text);
                while (g < growth.count && growth.length[g] < bytes) g++;
                if (g == growth.count) break;
                lags[count++] = (double) growth.pushed[g] / rate - end;
            }
            double sum = 0, most = 0;
            for (size_t i = 0; i < count; i++) {
                sum += lags[i];
                if (lags[i] > most) most = lags[i];
            }
            if (count) {
                printf("    %zu tokens settled before the end, %.3f s after their audio on average, %.3f s at most\n", count, sum / count, most);
            }
        }
        ok = ok && same && prefixes && early;
        free(found);
        free(growth.pushed);
        free(growth.length);
    }
    if (ok && !strcmp(speech_model_info_architecture(info), "zonos3-small-asr"))
        ok = check_two_at_once(model, samples, n, rate, &requested, want);
    free(want);
    speech_model_info_free(info);
    return ok ? 0 : 1;
}

/** Whether two transcriptions pushed in turn, with a request of the same audio between their pushes, each give the request's result. */
static int check_two_at_once(speech_model * model, const float * samples, size_t n, int rate, const StreamAsked * asked, const char * want) {
    speech_request * r = NULL;
    speech_transcription * t[2] = {NULL, NULL};
    if (speech_request_new(model, &r) != SPEECH_OK || set_asked(r, asked) != SPEECH_OK || speech_transcription_start(r, rate, &t[0]) != SPEECH_OK ||
        speech_transcription_start(r, rate, &t[1]) != SPEECH_OK) {
        return fail("two transcriptions");
    }
    speech_request_free(r);
    const size_t step = (size_t) rate * 37 / 100;
    int ok = 1, between = 0;
    for (size_t at = 0; at < n && ok; at += step) {
        const size_t m = step < n - at ? step : n - at;
        ok = speech_transcription_push(t[0], samples + at, m) == SPEECH_OK && speech_transcription_push(t[1], samples + at, m) == SPEECH_OK;
        if (ok && !between && at > n / 2) {
            speech_status status;
            char * middle = request_result(model, samples, n, rate, asked, &status);
            ok = middle && !strcmp(middle, want);
            between = 1;
            free(middle);
        }
    }
    for (int k = 0; k < 2 && ok; k++) {
        ok = speech_transcription_end(t[k]) == SPEECH_OK;
        char * found = ok ? written(speech_transcription_result(t[k])) : NULL;
        ok = ok && found && !strcmp(found, want);
        free(found);
    }
    speech_transcription_free(t[0]);
    speech_transcription_free(t[1]);
    printf("  two transcriptions pushed in turn, with a request between their pushes: %s\n", ok ? "each the request's result" : "DIFFER");
    return ok;
}

int check_transcription_stream_once(speech_model * model, const float * samples, size_t n, int rate) {
    speech_model_info * info = NULL;
    if (speech_model_get_info(model, &info) != SPEECH_OK) return fail("speech_model_get_info");
    int ok = 1;
    StreamAsked plain;
    memset(&plain, 0, sizeof plain);
    plain.timestamps = speech_model_info_takes(info, SPEECH_OPT_TIMESTAMPS);

    // Every chunk the model takes, in pieces of 10 ms and whole.
    double least = 0, most = 0;
    int exclusive = 0;
    if (speech_model_info_option_range(info, SPEECH_OPT_CHUNK_SIZE_MS, &least, &most, &exclusive) != SPEECH_OK) {
        return fail("the range of chunk_size_ms");
    }
    for (int chunk = (int) least; chunk <= (int) most; chunk += 80) {
        StreamAsked asked = plain;
        asked.chunk_size_ms = chunk;
        speech_status status;
        char * want = request_result(model, samples, n, rate, &asked, &status);
        if (!want) continue;
        for (int kind = 1; kind < N_PIECES; kind += 3) {
            char * found = NULL;
            int prefixes = 0;
            const int pushed = push_all(model, samples, n, rate, &asked, kind, &found, &prefixes, NULL) == SPEECH_OK;
            const int same = pushed && found && !strcmp(found, want);
            printf("  chunk %d ms, pieces of %s: result %s, texts %s\n", chunk, PIECES[kind], same ? "equal to the request's" : "DIFFERS",
                   prefixes ? "grow by prefixes" : "DO NOT grow by prefixes");
            ok = ok && same && prefixes;
            free(found);
        }
        free(want);
    }

    // Two at once, and a request between their pushes, in the chunk a transcription takes without one.
    StreamAsked chunked = plain;
    chunked.chunk_size_ms = stream_chunk(info, &plain);
    speech_status status;
    char * want = request_result(model, samples, n, rate, &chunked, &status);
    ok = ok && want && check_two_at_once(model, samples, n, rate, &chunked, want);
    free(want);

    // Keywords, which Haas-ASR's guard settles as the audio arrives: a vocabulary of names FLEURS' utterances say, at the
    // default alpha in pieces of every size, and boosted strongly, guarded and, where the model has a guard, not, in
    // pieces of 10 ms and whole. Each text read must be a prefix of the next and the end the request's text with the same
    // keywords. A model whose search writes the keywords, without a guard, takes them without readings and with times.
    const int guards = speech_model_info_takes(info, SPEECH_OPT_KEYWORDS_GUARD);
    if (speech_model_info_takes(info, SPEECH_OPT_KEYWORDS)) {
        const char * names = guards ? "Mendoza=メンドーサ\nSchengen=シェンゲン\nLiggins=リギンズ\nGreenwich=グリニッジ\nセシウム\nヨット=よっと"
                                    : "メンドーサ\nシェンゲン\nリギンズ\nグリニッジ\nセシウム\nヨット";
        for (int variant = 0; variant < (guards ? 3 : 2); variant++) {
            StreamAsked asked = chunked;
            if (guards) asked.timestamps = 0;
            asked.keywords = names;
            asked.keywords_alpha = variant ? 6 : 0;
            asked.unguarded = variant == 2;
            want = request_result(model, samples, n, rate, &asked, &status);
            if (!want) {
                ok = fail("speech_transcribe() with keywords and chunk_size_ms");
                continue;
            }
            for (int kind = variant ? 1 : 0; kind < N_PIECES; kind += variant ? 3 : 1) {
                char * found = NULL;
                int prefixes = 0;
                const int pushed = push_all(model, samples, n, rate, &asked, kind, &found, &prefixes, NULL) == SPEECH_OK;
                const int same = pushed && found && !strcmp(found, want);
                printf("  keywords%s%s, pieces of %s: result %s, texts %s\n", variant ? " at alpha 6" : "", variant == 2 ? " unguarded" : "", PIECES[kind],
                       same ? "equal to the request's" : "DIFFERS", prefixes ? "grow by prefixes" : "DO NOT grow by prefixes");
                if (!same) printf("    got\n%s\n    want\n%s\n", found ? found : "(none)", want);
                ok = ok && same && prefixes;
                free(found);
            }
            free(want);
        }
    }

    // Three times the rate: each sample three times, which the transcription resamples as the request does.
    float * tripled = (float *) malloc(3 * n * sizeof(float));
    for (size_t i = 0; i < 3 * n; i++) tripled[i] = samples[i / 3];
    want = request_result(model, tripled, 3 * n, 3 * rate, &chunked, &status);
    char * found = NULL;
    int prefixes = 0;
    const int same =
        want && push_all(model, tripled, 3 * n, 3 * rate, &plain, 1, &found, &prefixes, NULL) == SPEECH_OK && found && !strcmp(found, want);
    printf("  the audio at %d Hz in pieces of 10 ms: result %s\n", 3 * rate, same ? "equal to the request's" : "DIFFERS");
    ok = ok && same && prefixes;
    free(want);
    free(found);
    free(tripled);

    // Too little audio for the frontend, or none, is refused at the end as a request of it is.
    for (size_t few = 0; few <= 200; few += 100) {
        StreamAsked asked = chunked;
        want = few ? request_result(model, samples, few, rate, &asked, &status) : NULL;
        const speech_status request_status = few ? status : SPEECH_ERROR_OUT_OF_RANGE;
        const speech_status pushed = push_all(model, samples, few, rate, &plain, 4, &found, &prefixes, NULL);
        const int alike = pushed == request_status && (pushed != SPEECH_OK || (want && found && !strcmp(found, want)));
        printf("  %zu samples: the transcription's end gives %s, a request %s%s\n", few, speech_status_name(pushed),
               few ? "" : "of none cannot be made; want ", speech_status_name(request_status));
        ok = ok && alike && (pushed == SPEECH_OK || !strcmp(speech_last_error_option() ? speech_last_error_option() : "", "audio"));
        free(want);
        free(found);
        found = NULL;
    }

    // What a transcription refuses, each at the call that takes it.
    speech_request * r = NULL;
    speech_transcription * t = NULL;
    if (speech_request_new(model, &r) != SPEECH_OK) return fail("speech_request_new");
    ok &= expect(speech_transcription_start(NULL, rate, &t), SPEECH_ERROR_INVALID_ARGUMENT, NULL, "a transcription of no request") && !t;
    ok &= expect(speech_transcription_start(r, rate, NULL), SPEECH_ERROR_INVALID_ARGUMENT, NULL, "a transcription without its handle");
    ok &= expect(speech_transcription_start(r, 0, &t), SPEECH_ERROR_INVALID_ARGUMENT, "audio", "a transcription at 0 Hz") && !t;
    if (least < most) {
        ok &= expect(speech_request_set_int(r, SPEECH_OPT_CHUNK_SIZE_MS, (int64_t) least + 1), SPEECH_OK, NULL, "a chunk within the range");
        ok &= expect(speech_transcription_start(r, rate, &t), SPEECH_ERROR_OUT_OF_RANGE, "chunk_size_ms", "a chunk the model does not stream in") && !t;
    }
    ok &= expect(speech_request_set_int(r, SPEECH_OPT_CHUNK_SIZE_MS, (int64_t) least), SPEECH_OK, NULL, "the least chunk");
    if (speech_model_info_takes(info, SPEECH_OPT_RIGHT_CONTEXT_MS)) {
        ok &= expect(speech_request_set_int(r, SPEECH_OPT_RIGHT_CONTEXT_MS, 1), SPEECH_OK, NULL, "a right context within the range") &&
              expect(speech_transcription_start(r, rate, &t), SPEECH_ERROR_OUT_OF_RANGE, "right_context_ms", "a right context of no whole frame") &&
              !t &&
              expect(speech_request_set_int(r, SPEECH_OPT_RIGHT_CONTEXT_MS, 0), SPEECH_OK, NULL, "a right context of none");
    }
    if (guards) {
        ok &= expect(speech_request_set_string(r, SPEECH_OPT_KEYWORDS, "Haas=ハース"), SPEECH_OK, NULL, "keywords") &&
              expect(speech_request_set_bool(r, SPEECH_OPT_TIMESTAMPS, 1), SPEECH_OK, NULL, "timestamps") &&
              expect(speech_transcription_start(r, rate, &t), SPEECH_ERROR_INVALID_ARGUMENT, "timestamps", "timestamps with keywords") && !t &&
              expect(speech_request_set_bool(r, SPEECH_OPT_TIMESTAMPS, 0), SPEECH_OK, NULL, "no timestamps") &&
              expect(speech_request_set_string(r, SPEECH_OPT_KEYWORDS, ""), SPEECH_OK, NULL, "no keywords");
    }
    ok &= expect(speech_request_set_audio(r, samples, n, rate), SPEECH_OK, NULL, "audio on the request");
    ok &= expect(speech_transcription_start(r, rate, &t), SPEECH_ERROR_INVALID_ARGUMENT, "audio", "a transcription of a request with audio") && !t;
    speech_request_free(r);
    if (speech_request_new(model, &r) != SPEECH_OK || speech_transcription_start(r, rate, &t) != SPEECH_OK) return fail("a transcription");
    speech_request_free(r);
    ok &= speech_transcription_text(t) && !strcmp(speech_transcription_text(t), "") && !speech_transcription_result(t);
    ok &= expect(speech_transcription_push(t, NULL, 10), SPEECH_ERROR_INVALID_ARGUMENT, "audio", "NULL samples");
    ok &= expect(speech_transcription_push(t, NULL, 0), SPEECH_OK, NULL, "no samples after a refused push, which leaves the transcription open");
    speech_transcription_free(t);
    if (speech_request_new(model, &r) != SPEECH_OK || speech_transcription_start(r, rate, &t) != SPEECH_OK) return fail("a transcription");
    speech_request_free(r);
    ok &= expect(speech_transcription_push(t, NULL, 0), SPEECH_OK, NULL, "no samples") &&
          expect(speech_transcription_push(t, samples, n), SPEECH_OK, NULL, "the audio") &&
          !speech_transcription_result(t) && expect(speech_transcription_end(t), SPEECH_OK, NULL, "the end") && speech_transcription_result(t);
    ok &= expect(speech_transcription_push(t, samples, n), SPEECH_ERROR_INVALID_ARGUMENT, NULL, "a push after the end");
    ok &= expect(speech_transcription_end(t), SPEECH_ERROR_INVALID_ARGUMENT, NULL, "a second end");
    ok &= speech_transcription_result(t) != NULL;
    speech_transcription_free(t);
    speech_transcription_free(NULL);
    ok &= speech_transcription_text(NULL) == NULL && speech_transcription_result(NULL) == NULL;
    speech_model_info_free(info);
    return ok ? 0 : 1;
}

int check_transcription_refused(speech_model * model, int rate) {
    speech_request * r = NULL;
    speech_transcription * t = NULL;
    if (speech_request_new(model, &r) != SPEECH_OK) return fail("speech_request_new");
    const int ok =
        expect(speech_transcription_start(r, rate, &t), SPEECH_ERROR_UNSUPPORTED, NULL, "a transcription of audio given a piece at a time") && !t;
    speech_request_free(r);
    return ok ? 0 : 1;
}
