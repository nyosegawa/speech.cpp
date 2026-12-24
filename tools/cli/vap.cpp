// Predicts both speakers' activity for each frame of two synchronized recordings.
// Usage: speech vap MODEL A.wav B.wav [options]

#include <chrono>
#include <cstdio>

#include "commands.h"
#include "fetch.h"
#include "terminal.h"
#include "turn-taking.h"
#include "wave-input.h"

namespace {

int run_vap(const CommandLine & line, FILE * out) {
    const std::string path = model_file(line.args[0]);
    const speech_task task = speech_model_info_task(file_info(path).get());
    if (task != SPEECH_TASK_TURN_TAKING) {
        throw Failure(speech_status_name(SPEECH_ERROR_UNSUPPORTED), "",
                      path + " is a model of speech " + task_name(task) + "; give speech vap a turn-taking model");
    }
    const Wav a = read_audio(line.args[1]), b = read_audio(line.args[2]);
    try {
        check_turn_audio(a, b);
    } catch (const Failure & e) {
        throw Failure(e.code(), e.option(), line.args[e.option() == "file_a" ? 1 : 2] + ": " + e.what());
    }
    const auto start = std::chrono::steady_clock::now();
    terminal::Status loading("Loading " + argument_label(line.args[0]));
    const Model model = load_model(path, line.loading(false));
    const ModelInfo info = model_info(model.get());
    loading.done(loaded_line({info.get()}, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()));
    const Request request = new_request(model.get());
    const auto begin = std::chrono::steady_clock::now();
    predict_turns(request.get(), a, b, [&](const speech_turn_frame & frame) {
        if (std::fprintf(out, "%s\n", turn_frame_json(frame).c_str()) < 0 || std::fflush(out) != 0)
            throw Failure(speech_status_name(SPEECH_ERROR_IO), "", "cannot write a prediction to stdout; check the output stream");
        return true;
    });
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const double audio = (double) a.samples.size() / a.sample_rate;
    std::fprintf(stderr, "%.2f s of audio in %.3f s, RTFx %.2f\n", audio, elapsed, audio / elapsed);
    return 0;
}

}  // namespace

Command vap_command() {
    Command c;
    c.name = "vap";
    c.usage = "vap MODEL A.wav B.wav [options]";
    c.summary = "predict which speaker will talk next from two synchronized WAVE files";
    c.description =
        "Takes two mono WAVE files at 16 kHz of equal length, one per speaker including silence. Every complete\n"
        "80 ms gives one JSON line with time_sec at the frame's end, vad, p_now, p_future, p_bins, p_bins_now and\n"
        "p_bins_future, in speaker order A, B. A final partial frame gives no prediction.";
    c.flags = {device_flag("auto (the default), gpu, cpu or a name `speech devices` lists"), threads_flag()};
    c.model = ModelKind::TurnTaking;
    c.min_args = c.max_args = 3;
    c.run = run_vap;
    c.release_notice = ReleaseNotice::AtEnd;
    return c;
}
