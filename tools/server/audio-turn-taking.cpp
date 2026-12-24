#include "audio-turn-taking.h"

#include <thread>
#include <utility>
#include <vector>

#include "openai-api.h"
#include "turn-taking.h"

namespace server {

namespace {

struct TurnJob : Job {
    openai::TurnRequest audio;
    std::vector<speech_turn_frame> frames;
};

void predict(const std::shared_ptr<TurnJob> & job, uint64_t ticket) {
    run_in_turn(*job, job->served->turns(), ticket, "turn taking", [&] {
        return predict_turns(job->request.get(), job->audio.a, job->audio.b, [&](const speech_turn_frame & frame) {
            job->frames.push_back(frame);
            return !job->cancellation.cancelled();
        });
    }, [&](Clock::time_point) { return ", " + std::to_string(job->frames.size()) + " frames"; });
}

}  // namespace

void answer_turn_taking(std::shared_ptr<Served> served, const httplib::Request & req, httplib::Response & res) {
    auto job = std::make_shared<TurnJob>();
    job->served = served;
    job->method = req.method;
    job->path = req.path;
    job->client = req.remote_addr;
    try {
        std::vector<openai::FormPart> parts;
        for (const auto & [name, field] : req.form.fields) parts.push_back({name, field.content, "", false});
        for (const auto & [name, file] : req.form.files) parts.push_back({name, file.content, file.filename, true});
        const auto info = served->info();
        job->audio = openai::read_turn_request(req.is_multipart_form_data(), parts, speech_model_info_name(info.get()));
        check_turn_audio(job->audio.a, job->audio.b);
        job->frames.reserve(job->audio.a.samples.size() / speech_model_info_frame_samples(info.get()));
        job->request = new_request(served->get());
        apply_options(job->request.get(), served->defaults());
    } catch (const openai::ApiError & e) {
        openai::send_error(res, e);
        return;
    } catch (const Failure & e) {
        openai::send_error(res, openai::library_error(e));
        return;
    }

    std::thread(predict, job, served->turns().take()).detach();
    const LogLine log_line(*job);
    {
        std::unique_lock<std::mutex> lock(job->mutex);
        if (!wait_for(*job, lock, [] { return false; }, [&] { return req.is_connection_closed(); })) return;
        if (job->failure) {
            openai::send_error(res, openai::library_error(*job->failure));
            return;
        }
        if (job->status == SPEECH_CANCELLED) return;
    }
    std::string body = "{\"frames\":[";
    for (size_t i = 0; i < job->frames.size(); ++i) {
        if (i) body += ',';
        body += turn_frame_json(job->frames[i]);
    }
    res.set_content(body + "]}", "application/json");
}

}  // namespace server
