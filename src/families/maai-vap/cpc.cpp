#include "encoder.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "error.h"
#include "graph.h"

namespace maai_vap {
namespace {

using T = ggml_tensor *;
constexpr int H = 256;
constexpr int width[] = {10, 8, 4, 4, 4};
constexpr int stride[] = {5, 4, 2, 2, 2};
constexpr int padding[] = {3, 2, 1, 1, 1};
const Storage f32 = float32_storage();

class Cpc final : public Encoder {
public:
    Cpc(const ModelFile & m, ggml_backend_t backend) : m_(m), backend_(backend),
        alloc_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend))) {
        if (!alloc_) throw Error(Fault::OutOfMemory, "cannot allocate the VAP CPC graph");
    }
    ~Cpc() override { ggml_gallocr_free(alloc_); }

    std::vector<float> step(const float * a, const float * b) override {
        Graph g(1024);
        auto * c = g.ctx();
        const int prev = first_ ? 0 : 320;
        std::vector<float> audio;
        for (int i = 0; i < 2; ++i) {
            const float * src = i ? b : a;
            audio.insert(audio.end(), tail_[i], tail_[i] + prev);
            audio.insert(audio.end(), src, src + 1280);
            std::copy(src + 960, src + 1280, tail_[i]);
        }
        T x = g.input(audio, 1, prev + 1280, 2);
        for (int i = 0; i < 5; ++i) {
            std::string id = std::to_string(i);
            x = convolution(c, x, "cpc.gEncoder.conv" + id, stride[i], padding[i]);
            // ChannelNorm uses the sample variance. Scale both epsilon and the result of ggml's population norm.
            constexpr float correction = (H - 1.0f) / H;
            x = ggml_scale(c, ggml_norm(c, x, 1e-5f * correction), std::sqrt(correction));
            x = ggml_relu(c, affine(c, x, "cpc.gEncoder.batchNorm" + id));
        }
        // The last convolution frame needs the next chunk. Recompute it with two frames of left context.
        const int n = first_ ? 7 : 8;
        x = ggml_cont(c, ggml_view_3d(c, x, H, n, 2, x->nb[1], x->nb[2], first_ ? 0 : x->nb[1]));
        T inputs = ggml_reshape_3d(c, mul_mat(c, weight("weight_ih"), ggml_reshape_2d(c, x, H, n * 2)), 4 * H, n, 2);
        T h = g.input(h_, H, 2);
        T state = g.input(state_, H, 2);
        T history = g.input(history_, H, first_ ? 4 : 3, 2);
        T bias = ggml_add(c, weight("bias_ih"), weight("bias_hh"));
        for (int i = 0; i < n; ++i) {
            T input = ggml_view_2d(c, inputs, 4 * H, 2, inputs->nb[2], (size_t) i * inputs->nb[1]);
            T gates = ggml_add(c, ggml_add(c, mul_mat(c, weight("weight_hh"), h), input), bias);
            auto gate = [&](int j) { return ggml_cont(c, ggml_view_2d(c, gates, H, 2, gates->nb[1], j * H * sizeof(float))); };
            state = ggml_add(c, ggml_mul(c, ggml_sigmoid(c, gate(1)), state),
                             ggml_mul(c, ggml_sigmoid(c, gate(0)), ggml_tanh(c, gate(2))));
            h = ggml_mul(c, ggml_sigmoid(c, gate(3)), ggml_tanh(c, state));
            history = ggml_concat(c, history, ggml_reshape_3d(c, h, H, 1, 2), 1);
        }
        T next = ggml_cont(c, ggml_view_3d(c, history, H, 3, 2, history->nb[1], history->nb[2], 8 * history->nb[1]));
        x = convolution(c, history, "cpc.downsample.1", 2, 0);
        x = ggml_gelu_erf(c, affine(c, ggml_norm(c, x, 1e-5f), "cpc.downsample.2.ln"));
        x = ggml_norm(c, ggml_reshape_2d(c, x, 4 * H, 2), 1e-5f);
        T y = ggml_add(c, mul_mat(c, m_.tensor("proj.cpc12.weight"), x), m_.tensor("proj.cpc12.bias"));
        for (T t : {h, state, next, y}) g.output(t);
        g.compute(backend_, alloc_);
        Graph::read(h, h_);
        Graph::read(state, state_);
        Graph::read(next, history_);
        first_ = false;
        return Graph::read(y);
    }

private:
    T weight(const std::string & name) const { return m_.tensor("cpc.gAR.baseNet." + name + "_l0"); }

    T affine(ggml_context * c, T x, const std::string & name) const {
        return ggml_add(c, ggml_mul(c, x, m_.tensor(name + ".weight")), m_.tensor(name + ".bias"));
    }

    T convolution(ggml_context * c, T x, const std::string & name, int step, int pad) const {
        T w = m_.tensor(name + ".weight");
        T cols = ggml_im2col(c, w, ggml_cont(c, ggml_transpose(c, x)), step, 0, pad, 0, 1, 0, false, GGML_TYPE_F32);
        T y = mul_mat(c, ggml_reshape_2d(c, w, cols->ne[0], H), ggml_reshape_2d(c, cols, cols->ne[0], cols->ne[1] * 2));
        return ggml_reshape_3d(c, ggml_add(c, y, m_.tensor(name + ".bias")), H, cols->ne[1], 2);
    }

    const ModelFile & m_;
    ggml_backend_t backend_;
    ggml_gallocr_t alloc_;
    bool first_ = true;
    float tail_[2][320] = {};
    std::vector<float> h_ = std::vector<float>(2 * H);
    std::vector<float> state_ = std::vector<float>(2 * H);
    std::vector<float> history_ = std::vector<float>(8 * H);
};

}  // namespace

void cpc_tensors(const ModelFile & m, std::vector<TensorSpec> & t) {
    for (int i = 0; i < 5; ++i) {
        std::string id = std::to_string(i);
        t.push_back({"cpc.gEncoder.conv" + id + ".weight", {width[i], i ? H : 1, H}, f32});
        t.push_back({"cpc.gEncoder.conv" + id + ".bias", {H}, f32});
        t.push_back({"cpc.gEncoder.batchNorm" + id + ".weight", {H}, f32});
        t.push_back({"cpc.gEncoder.batchNorm" + id + ".bias", {H}, f32});
    }
    for (std::string kind : {"ih", "hh"}) {
        t.push_back({"cpc.gAR.baseNet.weight_" + kind + "_l0", {H, 4 * H}, f32});
        t.push_back({"cpc.gAR.baseNet.bias_" + kind + "_l0", {4 * H}, f32});
    }
    add_block(t, "cpc.downsample.", {{"1.weight", {5, H, H}, f32}, {"1.bias", {H}, f32},
                                    {"2.ln.weight", {H}, f32}, {"2.ln.bias", {H}, f32}});
    const int d = m.size("maai-vap.dim");
    t.push_back({"layer_logits.cpc12", {1}, f32});
    t.push_back({"proj.cpc12.weight", {4 * H, d}, f32});
    t.push_back({"proj.cpc12.bias", {d}, f32});
}

std::unique_ptr<Encoder> make_cpc(const ModelFile & m, ggml_backend_t backend) {
    return std::make_unique<Cpc>(m, backend);
}

}  // namespace maai_vap
