#pragma once

#include "qwen4_model.h"
#include "tiktoken_bpe.h"

#include <string>

namespace q4e {

struct HttpServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id = "qwen4-35b-a3b";
};

// Runs blocking OpenAI-compatible HTTP server on BSD sockets (/health, /v1/models, /v1/chat/completions).
int run_openai_http_server(Qwen4Model& model, const TiktokenBpe& tok, const HttpServerConfig& cfg);

// Requests a running run_openai_http_server() loop to stop and release its listening socket.
void request_http_server_stop();

} // namespace q4e
