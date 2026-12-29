#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/logprobs.hpp"
#ifdef USE_MACA
#include "basalt/kernels/native_mmvq.hpp"
#endif
#include "basalt/model/adapter.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/models/muse_glimmer/kernels.hpp"
#include "basalt/program/options.hpp"
#include "program/tokenizer/pretok_cased.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::models::muse_glimmer {
namespace {
using model::Result;
using model::Status;
using Sessions = std::vector<std::unique_ptr<model::ModelSession>>;
constexpr char Arch[] = "muse_glimmer";

model::ModelDesc geometry() {
    model::ModelDesc d;
    d.arch = Arch;
    d.n_layers = L;
    d.n_embd = D;
    d.n_vocab = V;
    d.context_length = Context;
    return d;
}

Result error(const std::string& why) { return {Status::Error, "Muse Glimmer: " + why}; }

class Session final : public model::ModelSession {
    const Weights& weights_;
    int cap_, device_;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> buffers_;
    Scratch* b_ = nullptr;
    uint16_t* kv_ = nullptr;
    int32_t *pick_ = nullptr, *history_ = nullptr;
    float *scratch_ = nullptr, *probs_ = nullptr;
    core::HeadDraws draws_;
    core::HeadRows rows_;
    kernels::SamplerParams params_;
    std::vector<int32_t> tokens_;
    int oldest_ = 0;

    void* take(size_t n) {
        bool ok = true;
        return core::device_take(buffers_, n, ok);
    }

    Result start(int64_t pos, const int32_t* ids, int n) {
        if (pos < 0 || pos > int64_t(tokens_.size()) || n < 0 || (n && !ids)) return error("invalid token range");
        if (pos + n > cap_) return {Status::Refused, "Muse Glimmer: context exceeded"};
        for (int i = 0; i < n; ++i)
            if (ids[i] < 0 || ids[i] >= V) return error("invalid token id");
        if (cudaSetDevice(device_) != cudaSuccess) return error("cannot select device");
        // Overwritten SWA cells cannot be restored by moving the cursor alone.
        if (pos < int64_t(tokens_.size()) && oldest_ > std::max(0, int(pos) + 1 - Window)) {
            for (int i = 0; i < pos; i += Batch)
                forward(weights_, b_, kv_, cap_, i, tokens_.data() + i, std::min(Batch, int(pos) - i), false, stream_);
            oldest_ = std::max(0, int(pos) - Ring);
        }
        tokens_.resize(size_t(pos));
        return {};
    }

public:
    Session(const Weights& w, int cap, int device) : weights_(w), cap_(cap), device_(device) {}
    ~Session() override {
        cudaSetDevice(device_);
        if (stream_) cudaStreamDestroy(stream_);
        for (void* p : buffers_) cudaFree(p);
    }

    bool init() {
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) return false;
        b_ = static_cast<Scratch*>(take(sizeof(Scratch)));
        kv_ = static_cast<uint16_t*>(take((39ull * Ring + 13ull * cap_) * 2 * K * sizeof(uint16_t)));
        pick_ = static_cast<int32_t*>(take(sizeof(int32_t)));
        history_ = static_cast<int32_t*>(take(size_t(cap_) * sizeof(int32_t)));
        scratch_ = static_cast<float*>(take(kernels::row_logprobs_scratch_floats(1, V) * sizeof(float)));
        probs_ = static_cast<float*>(take(kernels::kLogprobStride * sizeof(float)));
        draws_.init(V, [this](size_t bytes) { return take(bytes); });
        return b_ && kv_ && pick_ && history_ && scratch_ && probs_;
    }

    Result prefill_chunk(const model::PrefillRequest& r) override {
        if (r.n_images) return error("text only");
        if (auto v = start(r.pos, r.tokens, r.n_tokens); !v.ok()) return v;
        for (int i = 0; i < r.n_tokens;) {
            if (r.stop && r.stop()) break;
            const int n = std::min(Batch, r.n_tokens - i);
            forward(weights_, b_, kv_, cap_, int(r.pos) + i, r.tokens + i, n, false, stream_);
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return error("prompt forward failed");
            tokens_.insert(tokens_.end(), r.tokens + i, r.tokens + i + n);
            oldest_ = std::max(oldest_, int(tokens_.size()) - Ring);
            i += n;
            if (r.progress) r.progress(i);
        }
        return {};
    }

    Result decode_window(const model::DecodeRequest& r) override {
        if (r.n_tokens != 1 || r.history_len < 0 || r.history_len > cap_ || (r.history_len && !r.history))
            return error("expected one token and a valid penalty history");
        if (auto v = start(r.pos, r.tokens, 1); !v.ok()) return v;
        const int32_t input = r.tokens[0];
        forward(weights_, b_, kv_, cap_, int(r.pos), &input, 1, true, stream_);
        if (r.logits && cudaMemcpyAsync(r.logits, b_->logits, V * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
            return error("logits copy failed");
        if (r.history_len && cudaMemcpyAsync(history_, r.history, size_t(r.history_len) * sizeof(int32_t),
                                              cudaMemcpyHostToDevice, stream_) != cudaSuccess) return error("history copy failed");
        rows_ = {b_->logits, stream_, history_, r.history_len, nullptr};
        params_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
        if (!r.sampling) params_.greedy = true;
        if (r.next_token || r.row_tokens) {
            int32_t token = 0;
            if (auto v = resample_row(0, nullptr, nullptr, token); !v.ok()) return v;
            if (r.next_token) *r.next_token = token;
            if (r.row_tokens) *r.row_tokens = token;
        } else if (cudaStreamSynchronize(stream_) != cudaSuccess) return error("decode failed");
        tokens_.push_back(input);
        oldest_ = std::max(oldest_, int(tokens_.size()) - Ring);
        return {};
    }

    Result set_logit_bias(const float* bias) override {
        std::string err;
        return draws_.set_bias(bias, stream_, err) ? Result{} : error(err);
    }
    Result resample_row(int row, const uint32_t* mask, const float* bias, int32_t& token) override {
        if (row || !rows_.logits) return error("invalid draw row");
        std::string err;
        return draws_.redraw(rows_, row, params_, mask, bias, true, pick_, &token, err) ? Result{} : error(err);
    }
    Result row_logprobs(int row, int n, const int32_t* picks, int top, float* out) override {
        if (row || n != 1 || !rows_.logits || top < 0 || top > kernels::kLogprobMaxTop) return error("invalid logprob row");
        return draws_.logprobs(rows_, row, n, picks, top, scratch_, probs_, pick_, out) == core::HeadDraws::Logprobs::ok
            ? Result{} : error("logprobs failed");
    }
};

class Model final : public model::LoadedModel {
    model::ModelDesc desc_ = geometry();
    Weights w_{};
    uint8_t* data_ = nullptr;
    int device_ = 0;
    int capacity_ = 0;
#ifdef USE_MACA
    uint8_t* metadata_ = nullptr;

    bool pack_weights() {
        // A single temporary matrix keeps the source intact until all lanes have read it.
        constexpr size_t blocks = size_t(D / 256) * (V + L * (3 * Q + 3 * F));
        cudaStream_t stream = nullptr;
        void* tmp = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&metadata_), blocks * 32) != cudaSuccess ||
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return false;
        bool ok = cudaMalloc(&tmp, size_t(D / 256) * V * 144) == cudaSuccess;
        size_t offset = 0;
        auto pack = [&](Matrix& mat, int in, int out) {
            const int count = in / 256 * out;
            if (!ok || offset + count > blocks || cudaMemcpyAsync(tmp, mat.codes, size_t(count) * 144,
                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                ok = false;
                return;
            }
            auto* meta = metadata_ + offset * 32;
            kernels::maca_q4_pack_weights(tmp, mat.codes, meta, in, out, stream);
            mat.meta = meta;
            offset += count;
        };
        try {
            for (auto& a : w_.layers) {
                // Narrow K/V projections retain the native row layout for more parallel blocks.
                pack(a.q, D, Q);
                pack(a.gate, D, Q);
                pack(a.o, Q, D);
                pack(a.ff_gate, D, F);
                pack(a.up, D, F);
                pack(a.down, F, D);
            }
            pack(w_.head, D, V);
        } catch (const std::exception&) { ok = false; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        cudaStreamDestroy(stream);
        if (tmp) cudaFree(tmp);
        return ok && offset == blocks;
    }
#endif

public:
    ~Model() override {
        if (data_) {
            cudaSetDevice(device_);
#ifdef USE_MACA
            if (metadata_) cudaFree(metadata_);
#endif
            cudaFree(data_);
        }
    }
    const model::ModelDesc& desc() const override { return desc_; }
    Result plan(const model::LoadRequest& req, core::LoadPlan& reads, Sessions&) override {
        if (req.paths.empty() || req.sessions != 1 || req.vision || req.spec > 1 || req.max_context > Context ||
            (!req.kv.empty() && req.kv != "fp16")) return error("requires one text session, FP16 KV and no drafts");
        capacity_ = int(req.max_context > 0 ? req.max_context : program::kDefaultContext);
        core::ModelFile pack;
        std::string err;
        if (!pack.open(req.paths.front(), err) || !pack.load_meta(err) || !pack.register_gguf_view(err)) return error(err);
        const auto* sec = pack.find("gguf");
        if (!sec || !sec->bytes) return error("no gguf section");
        if (cudaGetDevice(&device_) != cudaSuccess || cudaMalloc(reinterpret_cast<void**>(&data_), sec->bytes) != cudaSuccess)
            return error("cannot allocate weights");
        try {
            GgufFile g(pack.path());
#ifdef USE_MACA
            std::vector<std::pair<uint64_t, uint64_t>> regions;
#endif
            auto tensor = [&](const std::string& name, uint64_t in, uint64_t out = 0) {
                auto t = g.find(name + ".weight");
                std::vector<uint64_t> shape{in};
                if (out) shape.push_back(out);
                if (!t || t->type != (out ? 12u : 0u) || t->shape != shape || t->offset < sec->offset || t->offset % 32 ||
                    t->offset - sec->offset > sec->bytes || tensor_payload_bytes(*t) > sec->bytes - (t->offset - sec->offset))
                    throw std::runtime_error("invalid tensor: " + name);
#ifdef USE_MACA
                regions.emplace_back(t->offset, t->offset + tensor_payload_bytes(*t));
#endif
                return data_ + (t->offset - sec->offset);
            };
            auto norm = [&](const std::string& name, int width = D) { return reinterpret_cast<const float*>(tensor(name, width)); };
            w_.embedding = tensor("token_embd", D, V);
            w_.head = tensor("output", D, V);
            w_.norm = norm("output_norm");
            for (int i = 0; i < L; ++i) {
                auto p = "blk." + std::to_string(i) + ".";
                w_.layers[i] = {tensor(p + "attn_q", D, Q), tensor(p + "attn_k", D, K), tensor(p + "attn_v", D, K),
                                tensor(p + "attn_gate", D, Q), tensor(p + "attn_output", Q, D), tensor(p + "ffn_gate", D, F),
                                tensor(p + "ffn_up", D, F), tensor(p + "ffn_down", F, D), norm(p + "attn_norm"),
                                norm(p + "post_attention_norm"), norm(p + "ffn_norm"), norm(p + "post_ffw_norm"),
                                norm(p + "attn_q_norm", H), norm(p + "attn_k_norm", H)};
            }
#ifdef USE_MACA
            std::sort(regions.begin(), regions.end());
            for (size_t i = 1; i < regions.size(); ++i)
                if (regions[i].first < regions[i - 1].second) return error("overlapping tensor storage");
#endif
        } catch (const std::exception& e) { return error(e.what()); }
        core::LoadItem item;
        item.file = reads.file(sec->path);
        item.off = sec->offset;
        item.bytes = sec->bytes;
        item.device = device_;
        item.dev = data_;
        reads.add(item);
        return {};
    }
    Result attach(const model::LoadRequest&, Sessions& sessions) override {
#ifdef USE_MACA
        if (cudaSetDevice(device_) != cudaSuccess || !pack_weights()) return error("cannot pack projection weights");
#endif
        auto s = std::make_unique<Session>(w_, capacity_, device_);
        if (!s->init()) return error("cannot allocate session");
        sessions.push_back(std::move(s));
        return {};
    }
};

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return Arch; }
    std::string validate(const GgufFile& g) const override {
        auto matches = [&](const char* key, int value) {
            auto v = g.get(std::string(Arch) + "." + key);
            return v && v->num() == value;
        };
        if (!matches("block_count", L) || !matches("embedding_length", D) || !matches("feed_forward_length", F) ||
            !matches("vocab_size", V) || !matches("attention.head_count", Q / H) || !matches("attention.head_count_kv", K / H) ||
            !matches("attention.sliding_window", Window) || !matches("context_length", Context)) return "unsupported Muse Glimmer geometry";
        return {};
    }
    model::ModelDesc describe(const GgufFile&) const override { return geometry(); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Model>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", Arch}; }
    int max_slots() const override { return 1; }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    model::TokenNames token_names() const override {
        return {{"<|eot|>", "<|end_of_text|>"}, "<|start|>", "", "", "assistant", "system"};
    }
    PreTokenizer pretokenizer() const override {
        return {"inkling2", [](const char* text, size_t n, std::vector<size_t>& ends) {
            program::tokenizer::pretok_cased(text, n, ends, {true, false});
        }, true};
    }
    program::grammar::ToolForm tool_form() const override { return {}; }
    model::KvFormats kv_formats() const override { return {{"fp16"}}; }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        return model::check_kv(kv_formats(), o.kv, "basalt muse_glimmer");
    }
};
} // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }
} // namespace basalt::models::muse_glimmer
