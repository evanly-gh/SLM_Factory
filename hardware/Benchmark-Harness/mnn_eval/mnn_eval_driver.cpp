// On-phone accuracy driver for MNN LLM models (counterpart of llama-server in ondevice_eval).
//
// Reads a prompts.jsonl (one JSON object per line with "index" and "rendered_prompt"), runs each prompt through
// MNN's Llm API with greedy decoding and NO chat template (the prompt is already fully rendered), and appends one
// JSON line per prompt to the output file. Resumable: indices already present in the output file are skipped.
//
//   mnn_eval_driver --model_dir DIR --prompts P.jsonl --out O.jsonl --backend cpu|opencl
//                   [--threads N] [--max_new N] [--max_all N] [--limit N] [--precision low|normal|high] [--memory low|normal|high]
//
// Config applied on top of DIR/config.json: sampler_type=greedy, use_template=false, reuse_kv=false,
// max_new_tokens, max_all_tokens, backend_type, thread_num (+ precision/memory only when given).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>

#include "llm/llm.hpp"
#include "rapidjson/document.h"
#include "rapidjson/stringbuffer.h"
#include "rapidjson/writer.h"

using namespace MNN::Transformer;

static std::string arg(int argc, char** argv, const char* name, const char* def = "") {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == name) return argv[i + 1];
    return def;
}

int main(int argc, char** argv) {
    std::string model_dir = arg(argc, argv, "--model_dir"), prompts = arg(argc, argv, "--prompts"),
                out_path = arg(argc, argv, "--out"), backend = arg(argc, argv, "--backend", "cpu"),
                threads = arg(argc, argv, "--threads", ""), max_new = arg(argc, argv, "--max_new", "256"),
                max_all = arg(argc, argv, "--max_all", "4096"), limit_s = arg(argc, argv, "--limit", "0"),
                precision = arg(argc, argv, "--precision"), memory = arg(argc, argv, "--memory");
    if (model_dir.empty() || prompts.empty() || out_path.empty()) {
        std::cerr << "usage: mnn_eval_driver --model_dir D --prompts P --out O --backend cpu|opencl [...]\n";
        return 2;
    }
    if (threads.empty()) threads = backend == "cpu" ? "4" : "68";  // 68 = OpenCL buffer + tuning-wide mode, per MNN docs
    const int limit = std::atoi(limit_s.c_str());
    const int max_new_tokens = std::atoi(max_new.c_str());

    std::set<int> done;
    {
        std::ifstream f(out_path);
        std::string line;
        while (std::getline(f, line)) {
            rapidjson::Document d;
            d.Parse(line.c_str());
            if (!d.HasParseError() && d.IsObject() && d.HasMember("index")) done.insert(d["index"].GetInt());
        }
    }

    std::unique_ptr<Llm> llm(Llm::createLLM(model_dir + "/config.json"));
    std::ostringstream cfg;
    cfg << "{\"sampler_type\":\"greedy\",\"use_template\":false,\"reuse_kv\":false,\"max_new_tokens\":" << max_new_tokens
        << ",\"max_all_tokens\":" << max_all << ",\"backend_type\":\"" << backend << "\",\"thread_num\":" << threads;
    if (!precision.empty()) cfg << ",\"precision\":\"" << precision << "\"";
    if (!memory.empty()) cfg << ",\"memory\":\"" << memory << "\"";
    cfg << "}";
    llm->set_config(cfg.str());
    auto t_load0 = std::chrono::steady_clock::now();
    if (!llm->load()) {
        std::cerr << "LOAD FAILED\n";
        return 3;
    }
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::cerr << "CONFIG " << llm->dump_config() << "\nLOAD_SECONDS " << load_s << "\n";

    std::ifstream pf(prompts);
    std::ofstream of(out_path, std::ios::app);
    std::string line;
    int n_done = 0, n_run = 0;
    while (std::getline(pf, line)) {
        if (line.empty()) continue;
        rapidjson::Document d;
        d.Parse(line.c_str());
        if (d.HasParseError() || !d.HasMember("index") || !d.HasMember("rendered_prompt")) continue;
        int idx = d["index"].GetInt();
        if (done.count(idx)) continue;
        if (limit > 0 && n_run >= limit) break;
        std::string prompt = d["rendered_prompt"].GetString();

        llm->reset();
        std::ostringstream os;
        auto t0 = std::chrono::steady_clock::now();
        llm->response(prompt, &os, nullptr, max_new_tokens);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const LlmContext* c = llm->getContext();

        rapidjson::StringBuffer sb;
        rapidjson::Writer<rapidjson::StringBuffer> w(sb);
        w.StartObject();
        w.Key("index"); w.Int(idx);
        w.Key("output"); w.String(os.str().c_str(), (rapidjson::SizeType)os.str().size());
        w.Key("prompt_tokens"); w.Int(c->prompt_len);
        w.Key("gen_tokens"); w.Int(c->gen_seq_len);
        w.Key("prefill_ms"); w.Double(c->prefill_us / 1000.0);
        w.Key("decode_ms"); w.Double(c->decode_us / 1000.0);
        w.Key("seconds"); w.Double(sec);
        w.EndObject();
        of << sb.GetString() << "\n";
        of.flush();
        ++n_run;
        if (n_run % 20 == 0) std::cerr << "PROGRESS " << (n_run + done.size()) << "\n";
    }
    std::cerr << "DONE ran=" << n_run << " skipped=" << done.size() << "\n";
    return 0;
}
