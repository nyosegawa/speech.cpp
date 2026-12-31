/*
 * The searches of a recognition model that takes beam_size, part of speech-api-check's transcribe mode: each search that
 * reference/chibi-asr-v2/dump.py ran on a clip, of the whole audio and of its stream, greedy and with each beam, without
 * and with keywords, asked through the options of the C API, its text with the fillers and without them compared byte
 * for byte with the package's; and what a request with such options is refused for before its work.
 */

#include <stdlib.h>
#include <string.h>

#include "speech-api-check.h"
#include "speech.h"

/** The keywords dump.py registers score 1.5 a character in greedy search, whose width the checkpoint has no score for. */
#define GREEDY_SCORE 1.5

/** The options of the search of width `beam`, 1 for greedy decoding, set on `r`. */
static speech_status set_search(speech_request * r, int beam, int stream, const char * keywords, const char * mode) {
    speech_status s = beam == 1 ? speech_request_set_string(r, SPEECH_OPT_DECODING, "greedy") : speech_request_set_int(r, SPEECH_OPT_BEAM_SIZE, beam);
    if (s == SPEECH_OK && stream) s = speech_request_set_int(r, SPEECH_OPT_CHUNK_SIZE_MS, 320);
    if (s == SPEECH_OK && keywords) s = speech_request_set_string(r, SPEECH_OPT_KEYWORDS, keywords);
    if (s == SPEECH_OK && keywords && beam == 1) s = speech_request_set_float(r, SPEECH_OPT_KEYWORDS_ALPHA, GREEDY_SCORE);
    if (s == SPEECH_OK) s = speech_request_set_string(r, SPEECH_OPT_TRANSCRIPT_MODE, mode);
    return s;
}

int check_searches(speech_model * model, const float * samples, size_t n, int rate, const char * dump) {
    static const int beams[] = {1, 4, 8};
    int ok = 1, same = 0, asked = 0;
    for (int k = 0; k < 24; k++) {
        const int stream = k & 1, words = k >> 1 & 1, clean = k >> 2 & 1, beam = beams[k / 8];
        char folder[4096], path[4096 + 16];
        size_t size = 0;
        snprintf(folder, sizeof folder, "%s/search/%s-beam%d%s", dump, stream ? "stream" : "full", beam, words ? "-words" : "");
        snprintf(path, sizeof path, "%s/%s.txt", folder, clean ? "clean" : "text");
        char * want = read_whole(path, &size), * keywords = NULL;
        if (words) {
            char list[4096 + 16];
            snprintf(list, sizeof list, "%s/words.txt", folder);
            keywords = read_whole(list, &size);
        }
        speech_request * r = NULL;
        if (!want || (words && !keywords)) {
            fprintf(stderr, "FAIL: there is no %s, or no words.txt beside it\n", path);
            return 1;
        }
        if (speech_request_new(model, &r) != SPEECH_OK || speech_request_set_audio(r, samples, n, rate) != SPEECH_OK ||
            set_search(r, beam, stream, keywords, clean ? "clean" : "verbatim") != SPEECH_OK || speech_transcribe(r) != SPEECH_OK) {
            return fail(folder);
        }
        const char * text = speech_result_text(speech_request_result(r));
        const int equal = is_dumped_text(path, text, want);
        if (!equal) printf("  %s, %s: the text DIFFERS\n    got  %s\n    want %s\n", folder, clean ? "clean" : "verbatim", text, want);
        asked++;
        same += equal;
        ok = ok && equal;
        speech_request_free(r);
        free(want);
        free(keywords);
    }
    printf("  %d of %d searches, greedy and with beams of 4 and 8, whole and streamed, with and without keywords and fillers: the package's text\n",
           same, asked);
    return ok ? 0 : 1;
}

int check_search_refusals(speech_model * model, const float * samples, size_t n, int rate) {
    speech_request * r = NULL;
    if (speech_request_new(model, &r) != SPEECH_OK || speech_request_set_audio(r, samples, n, rate) != SPEECH_OK) return fail("a request");
    const int ok =
        expect(speech_request_set_int(r, SPEECH_OPT_BEAM_SIZE, 5), SPEECH_OK, NULL, "a beam within the range") &&
        expect(speech_transcribe(r), SPEECH_ERROR_OUT_OF_RANGE, "beam_size", "a beam the model has no settings for") &&
        expect(speech_request_set_int(r, SPEECH_OPT_BEAM_SIZE, 4), SPEECH_OK, NULL, "a beam the model has settings for") &&
        expect(speech_request_set_string(r, SPEECH_OPT_DECODING, "greedy"), SPEECH_OK, NULL, "greedy decoding") &&
        expect(speech_transcribe(r), SPEECH_ERROR_INVALID_ARGUMENT, "beam_size", "beam_size with greedy decoding");
    speech_request_free(r);
    if (speech_request_new(model, &r) != SPEECH_OK || speech_request_set_audio(r, samples, n, rate) != SPEECH_OK) return fail("a request");
    const int scored =
        expect(speech_request_set_string(r, SPEECH_OPT_DECODING, "greedy"), SPEECH_OK, NULL, "greedy decoding") &&
        expect(speech_request_set_string(r, SPEECH_OPT_KEYWORDS, "東京"), SPEECH_OK, NULL, "a keyword") &&
        expect(speech_transcribe(r), SPEECH_ERROR_INVALID_ARGUMENT, "keywords_alpha", "greedy decoding with keywords and no score") &&
        expect(speech_request_set_float(r, SPEECH_OPT_KEYWORDS_ALPHA, GREEDY_SCORE), SPEECH_OK, NULL, "a score") &&
        expect(speech_transcribe(r), SPEECH_OK, NULL, "the same request with a score");
    speech_request_free(r);
    return ok && scored ? 0 : 1;
}
