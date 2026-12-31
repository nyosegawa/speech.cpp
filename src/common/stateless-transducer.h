#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "backend.h"
#include "graph.h"
#include "model-file.h"

/** The last two tokens a stateless decoder hears, the older first; -1 stands for none. */
using StatelessContext = std::array<int32_t, 2>;

/**
 * The stateless decoder and the joiner of icefall's transducers, which Kanaria and chibi-asr-v2 have: the decoder embeds
 * the context's two tokens, -1 as zeros, convolves them in decoder.groups groups with a ReLU, and projects; the joiner
 * adds an encoder frame and a decoder output, takes the tanh and projects to the vocabulary's logits. Both families' files
 * name the tensors alike (dec.embd, dec.conv, dec.proj, joint.out); the keys decoder.blank_id, decoder.groups and
 * decoder.initial_context stand under the family's prefix.
 */
class StatelessTransducer {
public:
    StatelessTransducer(const ModelFile & m, const std::string & prefix);

    /** Whether the matrices a decoding multiplies by, the decoder's projection and the joiner's, are quantized in `m`. */
    static bool quantized(const ModelFile & m);

    /** Whether the tensor `name` is one the decoder or the joiner reads. */
    static bool reads(const std::string & name);

    /** The decoder's outputs for `contexts`, [joint width, contexts]. */
    ggml_tensor * decoder(Graph & g, const std::vector<StatelessContext> & contexts) const;

    /** The logits of encoder frames `frames` ([joint width, n]) with decoder outputs `decoded` ([joint width, 1 or n]). */
    ggml_tensor * joiner(ggml_context * ctx, ggml_tensor * frames, ggml_tensor * decoded) const;

    StatelessContext initial_context() const { return initial_; }
    int blank() const { return blank_; }
    int vocab() const { return vocab_; }
    int width() const { return width_; }

private:
    const ModelFile & m_;
    StatelessContext initial_;
    int blank_, vocab_, width_, groups_;
};

/** The tokens a decoding emitted, in order, with the encoder frames it emitted them on. */
struct EmittedTokens {
    std::vector<int32_t> ids;
    std::vector<int64_t> frames;
};

/** Told the fraction of the frames a decoding has passed; answering false stops it, which returns what it has found. */
using DecodingProgress = std::function<bool(double done)>;

/**
 * The steps of a decoding of a stateless transducer on one backend, each a graph computed there, and greedy decoding by
 * them. The frames are rows of the encoder's output, projected for the joiner.
 */
class StatelessSteps {
public:
    StatelessSteps(const StatelessTransducer & transducer, ggml_backend_t backend);
    ~StatelessSteps();
    StatelessSteps(const StatelessSteps &) = delete;
    StatelessSteps & operator=(const StatelessSteps &) = delete;

    /**
     * What one decoding keeps of its steps: the decoder's outputs of the contexts it has heard, and the graphs it
     * computed, each a round trip to the backend. A decoding holds its own, so that what a model keeps does not grow with
     * the requests it serves, and past 4096 contexts, which only a long stream hears, it keeps those of its next step
     * alone.
     */
    struct Heard {
        std::map<StatelessContext, std::vector<float>> outputs;
        size_t graphs = 0;
    };

    /**
     * The decoder's outputs of `contexts`, [contexts, joint width] row-major: those `heard` lacks computed in one graph
     * and added to it, so that a context's output is computed once whichever others share its graph.
     */
    std::vector<float> decoded(Heard & heard, const std::vector<StatelessContext> & contexts);

    /** Computes `g`, a graph of the joiner's, on the backend and counts it. */
    void compute(Graph & g, Heard & heard);

    /** A greedy decoding: the tokens emitted so far, and where it stands. */
    struct Greedy {
        EmittedTokens tokens;
        StatelessContext context;
        /** The frames passed. */
        int64_t passed = 0;
        Heard heard;
    };

    /** A greedy decoding before its first frame. */
    Greedy start_greedy() const;

    /**
     * Continues `greedy` over the frames of `encoded` ([T, joint width] row-major): the argmax of each frame's logits, the
     * blank's less `blank_penalty`, the first of equal ones, emitted where it is not the blank and heard by the decoder,
     * one token at most on a frame. The decoder's output changes only when a token is emitted, so one graph evaluates the
     * joiner at a run of frames and the host takes the first frame whose argmax is a token.
     */
    void advance(Greedy & greedy, const std::vector<float> & encoded, float blank_penalty, const DecodingProgress & progress = {});

    const StatelessTransducer & transducer() const { return t_; }

private:
    const StatelessTransducer & t_;
    ggml_backend_t backend_;
    ggml_gallocr_t allocr_;
};

/** Where a decoding computes: on the CPU, from a copy of the tensors it reads there, or on the model's device. */
enum class DecodeOn { Cpu, Device };

/**
 * A model's stateless transducer and its steps wherever a request decodes: on the backend that holds the model, and, for
 * a model on another device, on the CPU from a copy of the transducer's tensors, which the first decoding there makes.
 * A model on the CPU computes without threads that wait between its graphs: they took chibi-asr-v2 in F32 from 190 to
 * 165 ms on 9.4 s of audio with a beam of 8 on a quiet Apple M5, but from 350 to 718 ms while 8 processes kept its cores
 * busy (4 threads, medians of 9 runs, 2026-12-31).
 */
class StatelessPlaces {
public:
    /** The transducer of `m`, on `backend`; its steps on the CPU compute with `threads` threads. */
    StatelessPlaces(const ModelFile & m, const std::string & prefix, ggml_backend_t backend, int threads);

    StatelessSteps & on(DecodeOn place);

    const StatelessTransducer & transducer() const { return transducer_; }

    /** Whether the model is on the CPU, where DecodeOn::Device decodes too. */
    bool on_cpu() const { return on_cpu_; }

private:
    /** The CPU's backend, with threads that wait between graphs, its copy of the transducer's tensors and its steps. */
    struct OnCpu {
        OnCpu(const ModelFile & device, const std::string & prefix, int threads);

        CpuThreadpool pool;
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend;
        ModelFile model;
        StatelessTransducer transducer;
        StatelessSteps steps;
    };

    const ModelFile & m_;
    std::string prefix_;
    int threads_;
    bool on_cpu_;
    StatelessTransducer transducer_;
    StatelessSteps steps_;
    std::unique_ptr<OnCpu> cpu_;
};
