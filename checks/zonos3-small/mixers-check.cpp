// Compares the dense first layer and independent attention and routing stages with Zyphra's reference.
// Usage: zonos3-small-mixers-check DUMP [cpu|gpu|DEVICE] [split]
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "delta-net.h"
#include "error.h"
#include "expert-placement.h"
#include "npy.h"
#include "zonos3-small/layout.h"
#include "zonos3-small/mixers.h"

namespace {

std::vector<TensorSpec> weights(const ModelFile & m) {
    static const Storage f = float32_storage();
    for (auto key : {"lm.eps", "lm.period"})
        if (!(m.f32(key) > 0 && std::isfinite(m.f32(key)))) throw std::runtime_error(std::string("invalid ") + key);
    std::vector<TensorSpec> spec = {{"queries", {2560, 97}, f}};
    add_block(spec, "blk.0.", {{"ssm_in_qkv", {2560, 6144}, f}, {"ssm_in_z", {2560, 3072}, f},
              {"ssm_in_a", {2560, 24}, f}, {"ssm_in_b", {2560, 24}, f}, {"ssm_conv1d", {4, 6144}, f},
              {"ssm_a_log", {24}, f}, {"ssm_dt_bias", {24}, f}, {"ssm_norm", {128}, f}, {"ssm_out", {3072, 2560}, f},
              {"attn_norm", {2560}, f}, {"ffn_norm", {2560}, f},
              {"up", {2560, 5120}, f}, {"gate", {2560, 5120}, f}, {"down", {5120, 2560}, f}});
    add_block(spec, "blk.1.", {{"router", {2560, 256}, f}, {"bias", {256}, f},
              {"compress", {2560, 640}, f}, {"expand", {640, 2560}, f}, {"up", {640, 64, 256}, f},
              {"gate", {640, 64, 256}, f}, {"down", {64, 640, 256}, f}});
    add_block(spec, "blk.3.", {{"attn_in", {2560, 5152}, f}, {"temp_abs", {32}, f}, {"wo", {4096, 2560}, f}});
    return spec;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const auto args = utf8_args(argc, argv);
        if (args.size() < 2 || args.size() > 4 || (args.size() == 4 && args[3] != "split")) {
            std::fprintf(stderr, "usage: zonos3-small-mixers-check DUMP [cpu|gpu|DEVICE] [split]\n");
            return 2;
        }
        const auto dir = std::filesystem::u8path(args[1]);
        const Layout layout = {"zonos3-small-mixers", 1, "run reference/zonos3-small/mixers.py again", weights};
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(init_backend(args.size() >= 3 ? args[2] : "cpu"), ggml_backend_free);
        const bool cpu = is_cpu_backend(backend.get());
        const auto path = (dir / "mixers.gguf").u8string();
        const bool split = args.size() == 4;
        const ModelFile file(path, layout);
        const auto all = [](const std::string &) { return true; };
        const uint64_t rest = file.weight_bytes() - 3ull * 640 * 64 * 256 * sizeof(float);
        ExpertPlacement placement(file, 4, 0, backend.get(), 2, "mixers", all, zonos3::is_expert, split ? rest : UINT64_MAX);
        if (split) {
            if (!placement.cpu() || placement.held() != 1) throw std::runtime_error("only layer 1 should need CPU experts");
            try {
                placement.allow(false);
                throw std::runtime_error("accepted a GPU-only request with CPU experts");
            } catch (const Error & e) {
                if (e.fault() != Fault::OutOfRange || e.input() != "experts_on_cpu") throw;
            }
        }
        placement.allow(true);
        const ModelFile m(path, layout, ModelFile::MappedCpu{[&](const std::string & name) {
            return !cpu && placement.place(name, backend.get()) == backend.get() ? backend.get() : nullptr;
        }});
        std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched(nullptr, ggml_backend_sched_free);
        if (split) {
            ggml_backend_t backends[] = {backend.get(), placement.cpu()};
            sched.reset(ggml_backend_sched_new(backends, nullptr, 2, 32768, false, false));
            if (!sched) throw std::runtime_error("cannot schedule mixer graph");
        }
        auto read = [&](std::string name) { return read_npy((dir / (name + ".npy")).u8string()); };
        auto input = read("input").f32, hidden = read("normalized").f32;
        const auto expected = read("experts").i32;
        const int n = (int) (input.size() / 2560);
        if (n < 3 || n > 512 || input.size() != (size_t) n * 2560 || input.size() != hidden.size() || expected.size() != (size_t) n * 8)
            throw std::runtime_error("invalid mixer inputs");
        const float eps = m.f32("lm.eps");
        bool ok = true;
        for (int chunk : {n, 3}) {
            DeltaNet recurrent(backend.get(), 1, 128, 128, 24, 4, 6144);
            ggml_backend_buffer_clear(recurrent.buffer, 0);
            KeysValues cache(backend.get(), 1, 128, 4, n);
            std::map<std::string, std::vector<float>> got;
            int mismatches = 0;
            for (int first = 0; first < n; first += chunk) {
                const int rows = std::min(n - first, chunk);
                Graph g;
                auto * c = g.ctx();
                auto slice = [&](const std::vector<float> & data) {
                    auto begin = data.begin() + first * 2560;
                    return g.input(std::vector<float>(begin, begin + rows * 2560), 2560, rows);
                };
                auto norm = [&](ggml_tensor * t, const std::string & name) {
                    return ggml_mul(c, ggml_rms_norm(c, t, eps), m.tensor("blk.0." + name));
                };
                auto * x = slice(input);
                auto * a = recurrent.mix(g, m, "blk.0.", 0, norm(x, "attn_norm"), eps);
                auto * mixed = zonos3::residual(g, {x}, a, m.tensor("queries"), 1, eps);
                auto * f = zonos3::dense(g, m, norm(mixed, "ffn_norm"));
                auto * y = slice(hidden);
                auto * attention = zonos3::attention(g, m, 3, y, cache, first, positions(g, first, rows), causal_mask(g, first, rows));
                auto chosen = zonos3::route(g, m, 1, y);
                std::map<std::string, ggml_tensor *> outputs = {{"mixer", a}, {"mixed", mixed}, {"dense", f},
                    {"hidden", ggml_add(c, a, f)}, {"attention", attention}, {"scores", chosen.scores},
                    {"routed", zonos3::experts(g, m, 1, y)}};
                for (const auto & entry : outputs) g.output(entry.second);
                auto * ids = ggml_cont(c, chosen.ids);
                g.output(ids);
                std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc(
                    ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())), ggml_gallocr_free);
                if (!alloc) throw std::runtime_error("cannot allocate mixer graph");
                if (sched) g.compute(sched.get());
                else g.compute(backend.get(), alloc.get());
                for (const auto & [name, tensor] : outputs) {
                    auto piece = Graph::read(tensor);
                    got[name].insert(got[name].end(), piece.begin(), piece.end());
                }
                std::vector<int32_t> selected(rows * 8);
                ggml_backend_tensor_get(ids, selected.data(), 0, selected.size() * sizeof(int32_t));
                for (size_t j = 0; j < selected.size(); ++j) mismatches += selected[j] != expected[first * 8 + j];
            }
            std::printf("Chunk of %d rows, %d of %d expert ids differ.\n", chunk, mismatches, n * 8);
            if (mismatches) ok = false;
            got["state"] = Graph::read(recurrent.delta[0]);
            got["tail"] = Graph::read(recurrent.conv[0]);
            for (const auto & [name, values] : got) {
                auto want = read(name).f32;
                if (want.size() != values.size()) throw std::runtime_error("invalid output shape for " + name);
                auto diff = compare(values, want);
                print_diff(name, diff);
                if (!(diff.snr_db >= (cpu ? 85 : 42))) ok = false;
            }
        }
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
