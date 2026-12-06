#include "qwen4/engine.hpp"
#include "qwen4/tokenizer.hpp"
#include "qwen4/vram_guard.hpp"

#include "httplib.h"
#include "json.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {

httplib::Server * g_server = nullptr;
std::atomic<bool> g_shutdown{false};

void handle_signal(int) {
    g_shutdown.store(true);
    if (g_server) g_server->stop();
}

int64_t unix_now() {
    return (int64_t)std::time(nullptr);
}

std::string make_req_id(const char * prefix) {
    static std::atomic<uint64_t> counter{1};
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s-%lld-%llu", prefix,
                  (long long)unix_now(), (unsigned long long)counter.fetch_add(1));
    return std::string(buf);
}

// Extract plain text from OpenAI message.content (string or [{"type":"text","text":"..."}])
std::string extract_content_text(const json & content) {
    if (content.is_string()) return content.get<std::string>();
    if (content.is_array()) {
        std::string out;
        for (const auto & item : content) {
            if (item.is_string()) {
                out += item.get<std::string>();
            } else if (item.is_object() && item.value("type", "") == "text") {
                out += item.value("text", "");
            }
        }
        return out;
    }
    return {};
}

// Build Qwen4 ChatML token sequence with strict anti-injection (message text uses parse_special=false!)
std::vector<int32_t> format_qwen4_chat_tokens(
    const qwen4::Qwen4Tokenizer & tok,
    const json & messages,
    bool enable_thinking,
    bool preserve_thinking)
{
    std::vector<int32_t> ids;
    auto push_tok = [&](int32_t id) { ids.push_back(id); };
    auto push_text = [&](const std::string & s) {
        auto v = tok.encode(s, false);
        ids.insert(ids.end(), v.begin(), v.end());
    };

    const int32_t im_start = tok.im_start_id();
    const int32_t im_end   = tok.im_end_id();
    const int32_t th_start = tok.think_start();
    const int32_t th_end   = tok.think_end();
    const int32_t nl_id    = tok.token_id("Ċ"); // '\n' (198)

    auto push_nl = [&]() {
        if (nl_id >= 0) push_tok(nl_id);
        else push_text("\n");
    };

    // Find last user message index (for preserve_thinking=false stripping of older turns)
    int last_user_idx = -1;
    if (messages.is_array()) {
        for (int i = 0; i < (int)messages.size(); ++i) {
            if (messages[i].is_object() && messages[i].value("role", "") == "user") {
                last_user_idx = i;
            }
        }
    }

    if (messages.is_array()) {
        for (int i = 0; i < (int)messages.size(); ++i) {
            const auto & m = messages[i];
            if (!m.is_object()) continue;
            const std::string role = m.value("role", "user");
            const std::string text = m.contains("content") ? extract_content_text(m["content"]) : "";

            if (role == "tool") {
                push_tok(im_start);
                push_text("user");
                push_nl();
                if (auto tr0 = tok.token_id("<tool_response>"); tr0 >= 0) {
                    push_tok(tr0); push_nl();
                    push_text(text); push_nl();
                    if (auto tr1 = tok.token_id("</tool_response>"); tr1 >= 0) push_tok(tr1);
                } else {
                    push_text("<tool_response>\n" + text + "\n</tool_response>");
                }
                push_tok(im_end);
                push_nl();
                continue;
            }

            push_tok(im_start);
            push_text(role);
            push_nl();

            if (role == "assistant") {
                std::string reasoning = m.contains("reasoning_content") && m["reasoning_content"].is_string()
                    ? m["reasoning_content"].get<std::string>() : "";
                if (!reasoning.empty() && (preserve_thinking || i > last_user_idx)) {
                    push_tok(th_start); push_nl();
                    push_text(reasoning);
                    if (reasoning.back() != '\n') push_nl();
                    push_tok(th_end); push_nl();
                }
                push_text(text);
            } else {
                push_text(text);
            }

            push_tok(im_end);
            push_nl();
        }
    }

    // Assistant generation prompt:
    //   Thinking ON  : <|im_start|>assistant\n<think>\n
    //   Thinking OFF : <|im_start|>assistant\n<think>\n</think>\n
    push_tok(im_start);
    push_text("assistant");
    push_nl();
    push_tok(th_start);
    push_nl();
    if (!enable_thinking) {
        push_tok(th_end);
        push_nl();
    }
    return ids;
}

// Streaming stop-string holdback filter: prevents partial stop strings from leaking out over SSE!
class StopStringFilter {
public:
    explicit StopStringFilter(std::vector<std::string> stops) : stops_(std::move(stops)) {
        for (const auto & s : stops_) {
            if (s.size() > max_stop_len_) max_stop_len_ = s.size();
        }
    }

    // Push newly decoded valid UTF-8 chunk. Returns safe-to-emit prefix; sets `hit_stop=true` if matched.
    std::string push(const std::string & chunk, bool & hit_stop) {
        hit_stop = false;
        if (stops_.empty()) return chunk;
        buf_.append(chunk);
        size_t earliest = std::string::npos;
        for (const auto & s : stops_) {
            if (s.empty()) continue;
            size_t f = buf_.find(s);
            if (f != std::string::npos && f < earliest) earliest = f;
        }
        if (earliest != std::string::npos) {
            hit_stop = true;
            std::string out = buf_.substr(0, earliest);
            buf_.clear();
            return out;
        }
        if (buf_.size() >= max_stop_len_) {
            size_t safe = buf_.size() - (max_stop_len_ - 1);
            // Don't split a UTF-8 continuation byte!
            while (safe > 0 && ((unsigned char)buf_[safe] & 0xC0) == 0x80) --safe;
            std::string out = buf_.substr(0, safe);
            buf_.erase(0, safe);
            return out;
        }
        return {};
    }

    std::string flush() {
        std::string out = std::move(buf_);
        buf_.clear();
        return out;
    }

private:
    std::vector<std::string> stops_;
    size_t max_stop_len_ = 0;
    std::string buf_;
};

struct ServerMetrics {
    std::atomic<uint64_t> requests_total{0};
    std::atomic<uint64_t> tokens_generated_total{0};
    std::atomic<uint64_t> prompt_tokens_total{0};
    double last_decode_tps = 0.0;
    double last_prefill_tps = 0.0;
    double last_mtp_acc = 0.0;
};

void set_cors(httplib::Response & res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path = "/home/nick/Documents/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
    std::string alias      = "qwen4-35b-a3b";
    std::string host       = "0.0.0.0";
    int         port       = 8080;

    qwen4::EngineOptions opts;
    opts.max_ctx           = 65536;
    opts.kv_type           = qwen4::KvQuantType::Q4_0;
    opts.enable_mtp        = true;
    opts.use_ic_draft_head = true;
    opts.draft_vocab_size  = 49152;
    opts.vram_margin_mib   = 1792;

    int  n_draft           = 2;
    bool use_graph         = true;
    bool default_thinking  = true;
    bool preserve_thinking = true;

    qwen4::SamplingParams default_sp;
    default_sp.temp             = 1.0f;
    default_sp.top_p            = 0.95f;
    default_sp.top_k            = 20;
    default_sp.min_p            = 0.0f;
    default_sp.presence_penalty = 0.0f;
    default_sp.repeat_penalty   = 1.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-m" || a == "--model") model_path = need(a.c_str());
        else if (a == "--alias") alias = need("--alias");
        else if (a == "--host") host = need("--host");
        else if (a == "--port") port = std::atoi(need("--port"));
        else if (a == "-c" || a == "--ctx" || a == "--ctx-size") opts.max_ctx = std::atoi(need(a.c_str()));
        else if (a == "--kv") {
            std::string kv = need("--kv");
            opts.kv_type = (kv == "q8_0") ? qwen4::KvQuantType::Q8_0 : qwen4::KvQuantType::Q4_0;
        } else if (a == "--mtp") n_draft = std::atoi(need("--mtp"));
        else if (a == "--draft-vocab") opts.draft_vocab_size = std::atoi(need("--draft-vocab"));
        else if (a == "--ic-head") opts.use_ic_draft_head = (std::atoi(need("--ic-head")) != 0);
        else if (a == "--vram-margin") opts.vram_margin_mib = (size_t)std::atoi(need("--vram-margin"));
        else if (a == "--graph") use_graph = (std::atoi(need("--graph")) != 0);
        else if (a == "--temp") default_sp.temp = std::strtof(need("--temp"), nullptr);
        else if (a == "--top-p") default_sp.top_p = std::strtof(need("--top-p"), nullptr);
        else if (a == "--top-k") default_sp.top_k = std::atoi(need("--top-k"));
        else if (a == "--min-p") default_sp.min_p = std::strtof(need("--min-p"), nullptr);
        else if (a == "--presence-penalty") default_sp.presence_penalty = std::strtof(need("--presence-penalty"), nullptr);
        else if (a == "--repeat-penalty") default_sp.repeat_penalty = std::strtof(need("--repeat-penalty"), nullptr);
        else if (a == "--reasoning") {
            std::string r = need("--reasoning");
            default_thinking = (r != "off" && r != "0" && r != "false");
        } else if (a == "--reasoning-preserve") {
            preserve_thinking = true;
        } else if (a == "--no-reasoning-preserve") {
            preserve_thinking = false;
        } else if (a == "-h" || a == "--help") {
            std::printf(
                "qwen4_hip_server — Bespoke RDNA3 (gfx1100) HIP OpenAI-compatible server for Qwen4-35B-A3B\n"
                "Usage: qwen4_hip_server [options]\n"
                "  -m, --model <path>         First GGUF shard path\n"
                "  --alias <name>             Model alias (default: qwen4-35b-a3b)\n"
                "  --host <addr>              Bind address (default: 0.0.0.0)\n"
                "  --port <port>              Bind port (default: 8080)\n"
                "  -c, --ctx <N>              Context length (default: 65536; supports up to 262144)\n"
                "  --kv <q4_0|q8_0>           KV cache quantization (default: q4_0)\n"
                "  --mtp <0..3>               NextN MTP draft tokens (default: 2; 0 disables MTP)\n"
                "  --draft-vocab <N>          Infinity-Cache draft head vocab (default: 49152)\n"
                "  --vram-margin <MiB>        VRAM safety margin for desktop GPU (default: 1792)\n"
                "  --temp / --top-p / --top-k / --min-p / --presence-penalty / --repeat-penalty\n"
                "  --reasoning <on|off>       Default thinking mode (default: on)\n"
                "  --reasoning-preserve       Keep reasoning_content in multi-turn history\n");
            return 0;
        }
    }

    if (n_draft <= 0) opts.enable_mtp = false;

    std::printf("[qwen4_hip_server] Loading GGUF tokenizer from %s ...\n", model_path.c_str());
    qwen4::Qwen4Tokenizer tokenizer;
    tokenizer.load_from_gguf(model_path);
    std::printf("[qwen4_hip_server] Tokenizer ready: vocab=%zu eos=%d think=(%d,%d)\n",
                tokenizer.vocab_size(), tokenizer.eos_id(), tokenizer.think_start(), tokenizer.think_end());

    qwen4::Qwen4Engine engine;
    engine.load(model_path, opts);
    engine.set_use_hip_graph(use_graph);

    // Warmup hipGraph capture (tiny 4-token run) so first real HTTP request has zero graph-capture latency!
    if (use_graph) {
        std::printf("[qwen4_hip_server] Warming up hipGraph capture...\n");
        std::vector<int32_t> warm_p = {tokenizer.im_start_id(), 846, 198, 9707, tokenizer.im_end_id()};
        qwen4::SamplingParams sp_g;
        sp_g.temp = 0.0f;
        (void)engine.generate_stream(warm_p, 8, n_draft, sp_g, {tokenizer.eos_id()}, nullptr);
        engine.reset_kv_and_state();
    }

    std::mutex engine_mtx;
    ServerMetrics metrics;

    httplib::Server svr;
    svr.set_read_timeout(600, 0);
    svr.set_write_timeout(600, 0);
    svr.set_idle_interval(0, 100000);
    g_server = &svr;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    svr.Options(R"(.*)", [](const httplib::Request &, httplib::Response & res) {
        set_cors(res);
        res.status = 204;
    });

    svr.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
        set_cors(res);
        const auto vs = qwen4::VramGuard::query(0);
        json j = {
            {"status", "ok"},
            {"model", alias},
            {"backend", "qwen4_hip_rdna3"},
            {"max_ctx", opts.max_ctx},
            {"kv_type", opts.kv_type == qwen4::KvQuantType::Q4_0 ? "q4_0" : "q8_0"},
            {"mtp_draft", n_draft},
            {"vram_used_mib", vs.sysfs_used_mib},
            {"vram_free_mib", vs.sysfs_free_mib},
            {"vram_total_mib", vs.total_mib},
        };
        res.set_content(j.dump(), "application/json");
    });

    auto handle_models = [&](const httplib::Request &, httplib::Response & res) {
        set_cors(res);
        json j = {
            {"object", "list"},
            {"data", json::array({
                {
                    {"id", alias},
                    {"object", "model"},
                    {"created", unix_now()},
                    {"owned_by", "rdna3-qwen4-opt"},
                    {"max_model_len", opts.max_ctx}
                }
            })}
        };
        res.set_content(j.dump(), "application/json");
    };
    svr.Get("/v1/models", handle_models);
    svr.Get("/models", handle_models);

    svr.Get("/props", [&](const httplib::Request &, httplib::Response & res) {
        set_cors(res);
        json j = {
            {"model_alias", alias},
            {"total_slots", 1},
            {"default_generation_settings", {
                {"n_ctx", opts.max_ctx},
                {"n_predict", -1},
                {"params", {
                    {"temperature", default_sp.temp},
                    {"top_p", default_sp.top_p},
                    {"top_k", default_sp.top_k},
                    {"min_p", default_sp.min_p},
                    {"presence_penalty", default_sp.presence_penalty},
                    {"repeat_penalty", default_sp.repeat_penalty}
                }}
            }}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr.Get("/metrics", [&](const httplib::Request &, httplib::Response & res) {
        set_cors(res);
        const auto vs = qwen4::VramGuard::query(0);
        const auto & st = engine.stats();
        const double hit_ratio = (st.moe_cache_hits + st.moe_cache_misses) > 0
            ? (double)st.moe_cache_hits / (double)(st.moe_cache_hits + st.moe_cache_misses) : 0.0;
        std::ostringstream os;
        os << "# TYPE qwen4_requests_total counter\n"
           << "qwen4_requests_total " << metrics.requests_total.load() << "\n"
           << "# TYPE qwen4_tokens_generated_total counter\n"
           << "qwen4_tokens_generated_total " << metrics.tokens_generated_total.load() << "\n"
           << "# TYPE qwen4_prompt_tokens_total counter\n"
           << "qwen4_prompt_tokens_total " << metrics.prompt_tokens_total.load() << "\n"
           << "# TYPE qwen4_decode_tps_last gauge\n"
           << "qwen4_decode_tps_last " << metrics.last_decode_tps << "\n"
           << "# TYPE qwen4_prefill_tps_last gauge\n"
           << "qwen4_prefill_tps_last " << metrics.last_prefill_tps << "\n"
           << "# TYPE qwen4_mtp_acceptance_ratio gauge\n"
           << "qwen4_mtp_acceptance_ratio " << metrics.last_mtp_acc << "\n"
           << "# TYPE qwen4_moe_cache_hit_ratio gauge\n"
           << "qwen4_moe_cache_hit_ratio " << hit_ratio << "\n"
           << "# TYPE qwen4_vram_used_mib gauge\n"
           << "qwen4_vram_used_mib " << vs.sysfs_used_mib << "\n"
           << "# TYPE qwen4_vram_free_mib gauge\n"
           << "qwen4_vram_free_mib " << vs.sysfs_free_mib << "\n";
        res.set_content(os.str(), "text/plain; version=0.0.4");
    });

    svr.Post("/tokenize", [&](const httplib::Request & req, httplib::Response & res) {
        set_cors(res);
        try {
            auto body = json::parse(req.body);
            std::string content = body.value("content", "");
            bool parse_special  = body.value("parse_special", true);
            auto ids = tokenizer.encode(content, parse_special);
            res.set_content(json{{"tokens", ids}}.dump(), "application/json");
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Post("/detokenize", [&](const httplib::Request & req, httplib::Response & res) {
        set_cors(res);
        try {
            auto body = json::parse(req.body);
            std::vector<int32_t> ids = body.at("tokens").get<std::vector<int32_t>>();
            res.set_content(json{{"content", tokenizer.decode(ids, false)}}.dump(), "application/json");
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // Helper: parse common OpenAI sampling + stop params
    auto parse_sampling = [&](const json & body, qwen4::SamplingParams & sp, int & max_tokens,
                              std::vector<std::string> & stop_strs) {
        sp = default_sp;
        if (body.contains("temperature") && body["temperature"].is_number()) sp.temp = body["temperature"].get<float>();
        if (body.contains("top_p") && body["top_p"].is_number()) sp.top_p = body["top_p"].get<float>();
        if (body.contains("top_k") && body["top_k"].is_number()) sp.top_k = body["top_k"].get<int>();
        if (body.contains("min_p") && body["min_p"].is_number()) sp.min_p = body["min_p"].get<float>();
        if (body.contains("presence_penalty") && body["presence_penalty"].is_number()) sp.presence_penalty = body["presence_penalty"].get<float>();
        if (body.contains("repeat_penalty") && body["repeat_penalty"].is_number()) sp.repeat_penalty = body["repeat_penalty"].get<float>();
        if (body.contains("seed") && body["seed"].is_number_integer()) sp.seed = (uint64_t)body["seed"].get<int64_t>();

        // Default: unlimited up to remaining context window (matches llama-server n_predict=-1)
        max_tokens = opts.max_ctx;
        if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number()) {
            max_tokens = (int)body["max_completion_tokens"].get<int64_t>();
        } else if (body.contains("max_tokens") && body["max_tokens"].is_number()) {
            max_tokens = (int)body["max_tokens"].get<int64_t>();
        } else if (body.contains("n_predict") && body["n_predict"].is_number()) {
            max_tokens = (int)body["n_predict"].get<int64_t>();
        }
        if (max_tokens <= 0) max_tokens = opts.max_ctx;

        stop_strs.clear();
        if (body.contains("stop")) {
            if (body["stop"].is_string()) {
                stop_strs.push_back(body["stop"].get<std::string>());
            } else if (body["stop"].is_array()) {
                for (const auto & s : body["stop"]) {
                    if (s.is_string()) stop_strs.push_back(s.get<std::string>());
                }
            }
        }
    };

    auto make_timings = [&](const qwen4::GenerateResult & gr) -> json {
        const int n_eval_prompt = std::max(1, gr.n_prompt_total - gr.n_prompt_reused);
        const double p_tps = gr.prefill_ms > 0.0 ? (double)n_eval_prompt / (gr.prefill_ms * 1e-3) : 0.0;
        const double d_tps = gr.decode_ms > 0.0 ? (double)gr.n_gen / (gr.decode_ms * 1e-3) : 0.0;
        const double acc   = gr.mtp.draft_proposed > 0
            ? (double)gr.mtp.draft_accepted / (double)gr.mtp.draft_proposed : 0.0;
        const auto & st = engine.stats();
        const double hit = (st.moe_cache_hits + st.moe_cache_misses) > 0
            ? (double)st.moe_cache_hits / (double)(st.moe_cache_hits + st.moe_cache_misses) : 1.0;

        metrics.requests_total.fetch_add(1);
        metrics.tokens_generated_total.fetch_add((uint64_t)gr.n_gen);
        metrics.prompt_tokens_total.fetch_add((uint64_t)gr.n_prompt_total);
        metrics.last_decode_tps  = d_tps;
        metrics.last_prefill_tps = p_tps;
        metrics.last_mtp_acc     = acc;

        return json{
            {"prompt_n", gr.n_prompt_total},
            {"prompt_reused", gr.n_prompt_reused},
            {"prompt_ms", gr.prefill_ms},
            {"prompt_per_second", p_tps},
            {"predicted_n", gr.n_gen},
            {"predicted_ms", gr.decode_ms},
            {"predicted_per_second", d_tps},
            {"mtp_acceptance_rate", acc},
            {"moe_cache_hit_rate", hit}
        };
    };

    // ------------------------------------------------------------------------
    // POST /v1/chat/completions (OpenAI Chat Completions, streaming & sync)
    // ------------------------------------------------------------------------
    svr.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        set_cors(res);
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }

        if (!body.contains("messages") || !body["messages"].is_array()) {
            res.status = 400;
            res.set_content(json{{"error", {{"message", "Missing 'messages' array"}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }

        bool enable_thinking = default_thinking;
        if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
            const auto & kw = body["chat_template_kwargs"];
            if (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean()) {
                enable_thinking = kw["enable_thinking"].get<bool>();
            }
        }
        if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
            const std::string re = body["reasoning_effort"].get<std::string>();
            if (re == "off" || re == "none") enable_thinking = false;
            else enable_thinking = true;
        }

        qwen4::SamplingParams sp;
        int max_tokens = 2048;
        std::vector<std::string> stop_strs;
        parse_sampling(body, sp, max_tokens, stop_strs);

        const bool stream = body.value("stream", false);
        bool include_usage = false;
        if (body.contains("stream_options") && body["stream_options"].is_object()) {
            include_usage = body["stream_options"].value("include_usage", false);
        }
        const std::string req_model = body.value("model", alias);
        const std::string req_id = make_req_id("chatcmpl");
        const int64_t created = unix_now();

        const auto prompt_ids = format_qwen4_chat_tokens(tokenizer, body["messages"], enable_thinking, preserve_thinking);
        const std::vector<int32_t> stop_ids = {tokenizer.eos_id(), tokenizer.eot_id(), tokenizer.im_end_id()};
        const int32_t think_end_id = tokenizer.think_end();

        if (!stream) {
            std::lock_guard<std::mutex> lk(engine_mtx);
            bool in_thinking = enable_thinking;
            std::string reasoning_text;
            std::string content_text;
            qwen4::Utf8StreamBuffer u8;
            StopStringFilter stop_filt(stop_strs);

            try {
                auto gr = engine.generate_stream(
                    prompt_ids, max_tokens, n_draft, sp, stop_ids,
                    [&](int32_t tok) -> bool {
                        if (tok == think_end_id && in_thinking) {
                            reasoning_text += u8.flush();
                            in_thinking = false;
                            return true;
                        }
                        if (tokenizer.is_special(tok)) return true;
                        std::string piece = u8.push(tokenizer.token_bytes(tok, true));
                        if (piece.empty()) return true;
                        if (in_thinking) {
                            reasoning_text += piece;
                            return true;
                        }
                        bool hit_stop = false;
                        content_text += stop_filt.push(piece, hit_stop);
                        return !hit_stop;
                    },
                    &g_shutdown);

                std::string tail = u8.flush();
                if (in_thinking) reasoning_text += tail;
                else {
                    bool hit_stop = false;
                    content_text += stop_filt.push(tail, hit_stop);
                    if (!hit_stop) content_text += stop_filt.flush();
                }

                // Strip leading single newline right after </think>
                if (!content_text.empty() && content_text[0] == '\n' && enable_thinking) {
                    content_text.erase(0, 1);
                }

                json msg = {{"role", "assistant"}, {"content", content_text}};
                if (!reasoning_text.empty()) msg["reasoning_content"] = reasoning_text;

                json resp = {
                    {"id", req_id},
                    {"object", "chat.completion"},
                    {"created", created},
                    {"model", req_model},
                    {"choices", json::array({
                        {{"index", 0}, {"message", msg}, {"finish_reason", gr.finish_reason}}
                    })},
                    {"usage", {
                        {"prompt_tokens", gr.n_prompt_total},
                        {"completion_tokens", gr.n_gen},
                        {"total_tokens", gr.n_prompt_total + gr.n_gen}
                    }},
                    {"timings", make_timings(gr)}
                };
                res.set_content(resp.dump(), "application/json");
            } catch (const std::exception & e) {
                res.status = 500;
                res.set_content(json{{"error", {{"message", e.what()}, {"type", "server_error"}}}}.dump(), "application/json");
            }
            return;
        }

        // SSE streaming response
        res.set_chunked_content_provider(
            "text/event-stream",
            [&, prompt_ids, max_tokens, sp, stop_strs, stop_ids, enable_thinking,
             include_usage, req_model, req_id, created, think_end_id](size_t, httplib::DataSink & sink) -> bool {
                std::lock_guard<std::mutex> lk(engine_mtx);

                auto send_sse = [&](const json & payload) -> bool {
                    std::string line = "data: " + payload.dump() + "\n\n";
                    return sink.write(line.data(), line.size());
                };

                // Initial role delta
                if (!send_sse({
                    {"id", req_id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", req_model},
                    {"choices", json::array({{{"index", 0}, {"delta", {{"role", "assistant"}}}, {"finish_reason", nullptr}}})}
                })) {
                    sink.done();
                    return false;
                }

                bool in_thinking = enable_thinking;
                bool skip_first_content_nl = enable_thinking;
                qwen4::Utf8StreamBuffer u8;
                StopStringFilter stop_filt(stop_strs);

                auto emit_delta = [&](const char * field, const std::string & text) -> bool {
                    if (text.empty()) return true;
                    return send_sse({
                        {"id", req_id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", req_model},
                        {"choices", json::array({{{"index", 0}, {"delta", {{field, text}}}, {"finish_reason", nullptr}}})}
                    });
                };

                qwen4::GenerateResult gr;
                try {
                    gr = engine.generate_stream(
                        prompt_ids, max_tokens, n_draft, sp, stop_ids,
                        [&](int32_t tok) -> bool {
                            if (tok == think_end_id && in_thinking) {
                                std::string rem = u8.flush();
                                if (!rem.empty() && !emit_delta("reasoning_content", rem)) return false;
                                in_thinking = false;
                                return true;
                            }
                            if (tokenizer.is_special(tok)) return true;
                            std::string piece = u8.push(tokenizer.token_bytes(tok, true));
                            if (piece.empty()) return true;
                            if (in_thinking) {
                                return emit_delta("reasoning_content", piece);
                            }
                            if (skip_first_content_nl) {
                                skip_first_content_nl = false;
                                if (!piece.empty() && piece[0] == '\n') piece.erase(0, 1);
                                if (piece.empty()) return true;
                            }
                            bool hit_stop = false;
                            std::string safe = stop_filt.push(piece, hit_stop);
                            if (!safe.empty() && !emit_delta("content", safe)) return false;
                            return !hit_stop;
                        },
                        &g_shutdown);

                    std::string tail = u8.flush();
                    if (in_thinking) {
                        (void)emit_delta("reasoning_content", tail);
                    } else {
                        bool hit_stop = false;
                        std::string safe = stop_filt.push(tail, hit_stop);
                        if (!hit_stop) safe += stop_filt.flush();
                        (void)emit_delta("content", safe);
                    }

                    json final_chunk = {
                        {"id", req_id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", req_model},
                        {"choices", json::array({{{"index", 0}, {"delta", json::object()}, {"finish_reason", gr.finish_reason}}})},
                        {"timings", make_timings(gr)}
                    };
                    if (include_usage) {
                        final_chunk["usage"] = {
                            {"prompt_tokens", gr.n_prompt_total},
                            {"completion_tokens", gr.n_gen},
                            {"total_tokens", gr.n_prompt_total + gr.n_gen}
                        };
                    }
                    (void)send_sse(final_chunk);
                    const char * done_line = "data: [DONE]\n\n";
                    sink.write(done_line, std::strlen(done_line));
                } catch (const std::exception & e) {
                    (void)send_sse({{"error", {{"message", e.what()}}}});
                }
                sink.done();
                return true;
            });
    });

    // ------------------------------------------------------------------------
    // POST /v1/completions & /completion (Raw text completion, streaming & sync)
    // ------------------------------------------------------------------------
    auto handle_completions = [&](const httplib::Request & req, httplib::Response & res) {
        set_cors(res);
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
            return;
        }

        std::string prompt = body.value("prompt", "");
        if (prompt.empty()) {
            res.status = 400;
            res.set_content(json{{"error", "Missing 'prompt'"}}.dump(), "application/json");
            return;
        }

        qwen4::SamplingParams sp;
        int max_tokens = 256;
        std::vector<std::string> stop_strs;
        parse_sampling(body, sp, max_tokens, stop_strs);

        const bool stream = body.value("stream", false);
        const std::string req_model = body.value("model", alias);
        const std::string req_id = make_req_id("cmpl");
        const int64_t created = unix_now();
        const auto prompt_ids = tokenizer.encode(prompt, true);
        const std::vector<int32_t> stop_ids = {tokenizer.eos_id(), tokenizer.eot_id(), tokenizer.im_end_id()};

        if (!stream) {
            std::lock_guard<std::mutex> lk(engine_mtx);
            std::string text;
            qwen4::Utf8StreamBuffer u8;
            StopStringFilter stop_filt(stop_strs);

            try {
                auto gr = engine.generate_stream(
                    prompt_ids, max_tokens, n_draft, sp, stop_ids,
                    [&](int32_t tok) -> bool {
                        if (tokenizer.is_special(tok)) return true;
                        std::string piece = u8.push(tokenizer.token_bytes(tok, true));
                        if (piece.empty()) return true;
                        bool hit_stop = false;
                        text += stop_filt.push(piece, hit_stop);
                        return !hit_stop;
                    },
                    &g_shutdown);

                bool hit_stop = false;
                text += stop_filt.push(u8.flush(), hit_stop);
                if (!hit_stop) text += stop_filt.flush();

                json resp = {
                    {"id", req_id},
                    {"object", "text_completion"},
                    {"created", created},
                    {"model", req_model},
                    {"choices", json::array({{{"index", 0}, {"text", text}, {"finish_reason", gr.finish_reason}}})},
                    {"content", text},
                    {"usage", {
                        {"prompt_tokens", gr.n_prompt_total},
                        {"completion_tokens", gr.n_gen},
                        {"total_tokens", gr.n_prompt_total + gr.n_gen}
                    }},
                    {"timings", make_timings(gr)}
                };
                res.set_content(resp.dump(), "application/json");
            } catch (const std::exception & e) {
                res.status = 500;
                res.set_content(json{{"error", e.what()}}.dump(), "application/json");
            }
            return;
        }

        res.set_chunked_content_provider(
            "text/event-stream",
            [&, prompt_ids, max_tokens, sp, stop_strs, stop_ids, req_model, req_id, created](size_t, httplib::DataSink & sink) -> bool {
                std::lock_guard<std::mutex> lk(engine_mtx);
                auto send_sse = [&](const json & payload) -> bool {
                    std::string line = "data: " + payload.dump() + "\n\n";
                    return sink.write(line.data(), line.size());
                };
                qwen4::Utf8StreamBuffer u8;
                StopStringFilter stop_filt(stop_strs);
                try {
                    auto gr = engine.generate_stream(
                        prompt_ids, max_tokens, n_draft, sp, stop_ids,
                        [&](int32_t tok) -> bool {
                            if (tokenizer.is_special(tok)) return true;
                            std::string piece = u8.push(tokenizer.token_bytes(tok, true));
                            if (piece.empty()) return true;
                            bool hit_stop = false;
                            std::string safe = stop_filt.push(piece, hit_stop);
                            if (!safe.empty()) {
                                if (!send_sse({
                                    {"id", req_id}, {"object", "text_completion"}, {"created", created}, {"model", req_model},
                                    {"choices", json::array({{{"index", 0}, {"text", safe}, {"finish_reason", nullptr}}})}
                                })) return false;
                            }
                            return !hit_stop;
                        },
                        &g_shutdown);
                    bool hit_stop = false;
                    std::string tail = stop_filt.push(u8.flush(), hit_stop);
                    if (!hit_stop) tail += stop_filt.flush();
                    if (!tail.empty()) {
                        (void)send_sse({
                            {"id", req_id}, {"object", "text_completion"}, {"created", created}, {"model", req_model},
                            {"choices", json::array({{{"index", 0}, {"text", tail}, {"finish_reason", nullptr}}})}
                        });
                    }
                    (void)send_sse({
                        {"id", req_id}, {"object", "text_completion"}, {"created", created}, {"model", req_model},
                        {"choices", json::array({{{"index", 0}, {"text", ""}, {"finish_reason", gr.finish_reason}}})},
                        {"timings", make_timings(gr)}
                    });
                    const char * done_line = "data: [DONE]\n\n";
                    sink.write(done_line, std::strlen(done_line));
                } catch (const std::exception & e) {
                    (void)send_sse({{"error", e.what()}});
                }
                sink.done();
                return true;
            });
    };
    svr.Post("/v1/completions", handle_completions);
    svr.Post("/completion", handle_completions);

    const auto vs = qwen4::VramGuard::query(0);
    std::printf("[qwen4_hip_server] Listening on http://%s:%d | model=%s | ctx=%d kv=%s mtp=%d | VRAM=%zu/%zu MiB (free=%zu MiB)\n",
                host.c_str(), port, alias.c_str(), opts.max_ctx,
                opts.kv_type == qwen4::KvQuantType::Q4_0 ? "q4_0" : "q8_0",
                n_draft, vs.sysfs_used_mib, vs.total_mib, vs.sysfs_free_mib);
    std::fflush(stdout);

    if (!svr.listen(host, port)) {
        std::fprintf(stderr, "[qwen4_hip_server] Failed to bind %s:%d\n", host.c_str(), port);
        return 1;
    }
    std::printf("[qwen4_hip_server] Clean shutdown complete.\n");
    return 0;
}
