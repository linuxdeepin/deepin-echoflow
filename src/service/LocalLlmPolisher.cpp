// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "LocalLlmPolisher.h"

#include "PolishPrompt.h"
#include "log.h"

#include "crispasr_chat.h"
#include "llama.h"

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

namespace echoflow {

namespace {

// System prompt, few-shot turns and a long dictation fit comfortably; a
// larger window only costs KV memory.
constexpr int kContextTokens = 2048;
constexpr auto kModelReadyTimeout = std::chrono::seconds(60);

// llama.cpp dumps every GGUF key and tensor at load; keep the service log
// readable by passing only errors through.
void forwardErrors(ggml_log_level level, const char* text, void*)
{
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

std::vector<crispasr_chat_message> chatMessages(const std::vector<PolishMessage>& messages)
{
    std::vector<crispasr_chat_message> out;
    out.reserve(messages.size());
    for (const auto& message : messages) {
        out.push_back({ message.role.c_str(), message.content.c_str() });
    }
    return out;
}

}  // namespace

LocalLlmPolisher::LocalLlmPolisher(std::string modelPath, int threads, bool logOutput)
    : modelPath_(std::move(modelPath))
    , threads_(threads)
    , logOutput_(logOutput)
{
}

LocalLlmPolisher::~LocalLlmPolisher()
{
    if (preloadThread_.joinable()) {
        preloadThread_.join();
    }
    std::lock_guard<std::mutex> lock(modelMutex_);
    crispasr_chat_close(session_);
    session_ = nullptr;
}

void LocalLlmPolisher::preload()
{
    {
        std::lock_guard<std::mutex> lock(stateMutex_);
        if (loadState_ != LoadState::NotStarted) {
            return;
        }
        loadState_ = LoadState::Loading;
    }

    try {
        preloadThread_ = std::thread([this] {
            bool loaded = false;
            std::string error;
            try {
                {
                    std::lock_guard<std::mutex> lock(modelMutex_);
                    ensureLoadedLocked();
                    warmUpLocked();
                    loaded = session_ != nullptr;
                    error = loadError_;
                }
            } catch (const std::exception& exception) {
                error = exception.what();
                log(std::string("polish preload failed: ") + error);
            } catch (...) {
                error = "unknown preload failure";
                log("polish preload failed: unknown error");
            }

            {
                std::lock_guard<std::mutex> lock(stateMutex_);
                // A readiness timeout is terminal for this polisher. The
                // native load cannot be interrupted safely, but a late result
                // must not reactivate a session after callers fell back to raw.
                if (loadState_ == LoadState::Loading) {
                    loadState_ = loaded ? LoadState::Ready : LoadState::Failed;
                    stateError_ = std::move(error);
                }
            }
            readyCondition_.notify_all();
        });
    } catch (const std::exception& error) {
        const std::string failure = std::string("could not start preload thread: ") + error.what();
        {
            std::lock_guard<std::mutex> lock(stateMutex_);
            loadState_ = LoadState::Failed;
            stateError_ = failure;
        }
        log("polish preload failed: " + failure);
        readyCondition_.notify_all();
    } catch (...) {
        const std::string failure = "could not start preload thread: unknown error";
        {
            std::lock_guard<std::mutex> lock(stateMutex_);
            loadState_ = LoadState::Failed;
            stateError_ = failure;
        }
        log("polish preload failed: " + failure);
        readyCondition_.notify_all();
    }
}

void LocalLlmPolisher::waitUntilReady(const std::function<bool()>& shouldAbort)
{
    preload();
    std::unique_lock<std::mutex> lock(stateMutex_);
    const auto deadline = std::chrono::steady_clock::now() + kModelReadyTimeout;
    while (loadState_ == LoadState::Loading) {
        if (shouldAbort && shouldAbort()) {
            throw std::runtime_error("aborted");
        }
        if (readyCondition_.wait_until(lock, deadline) == std::cv_status::timeout &&
            loadState_ == LoadState::Loading) {
            loadState_ = LoadState::Failed;
            stateError_ = "model readiness timed out after " +
                std::to_string(kModelReadyTimeout.count()) + " seconds";
            log("polish model unavailable: " + stateError_);
            readyCondition_.notify_all();
            break;
        }
    }
    if (shouldAbort && shouldAbort()) {
        throw std::runtime_error("aborted");
    }
    // Failed is returned as a state rather than thrown here so streaming
    // callers can detect it and stop retrying every queued text piece.
}

bool LocalLlmPolisher::isPermanentlyUnavailable() const
{
    std::lock_guard<std::mutex> lock(stateMutex_);
    return loadState_ == LoadState::Failed;
}

void LocalLlmPolisher::ensureLoadedLocked()
{
    if (loadAttempted_) {
        return;
    }
    loadAttempted_ = true;

    const auto started = std::chrono::steady_clock::now();
    crispasr_chat_open_params params;
    crispasr_chat_open_params_default(&params);
    params.n_threads = threads_;
    params.n_threads_batch = threads_;
    params.n_ctx = kContextTokens;
    params.n_gpu_layers = 0;

    llama_log_set(forwardErrors, nullptr);
    crispasr_chat_error err {};
    session_ = crispasr_chat_open(modelPath_.c_str(), &params, &err);
    if (!session_) {
        loadError_ = err.message[0] != '\0' ? err.message : "failed to open model";
        log("polish model load failed: " + modelPath_ + ": " + loadError_);
        return;
    }
    crispasr_chat_set_abort_callback(session_, &LocalLlmPolisher::continueGeneration, this);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    log("polish model loaded in " + std::to_string(elapsed.count()) + " ms: " + modelPath_);
}

void LocalLlmPolisher::warmUpLocked()
{
    if (!session_) {
        return;
    }
    // Prefill the fixed system/few-shot prefix so the first dictation only
    // decodes its own transcript; the session keeps the shared KV prefix.
    const auto started = std::chrono::steady_clock::now();
    const auto polishMessages = buildPolishMessages(std::string());
    const auto messages = chatMessages(polishMessages);
    crispasr_chat_generate_params params;
    crispasr_chat_generate_params_default(&params);
    params.prefill_only = true;
    crispasr_chat_error err {};
    char* reply = crispasr_chat_generate(
        session_, messages.data(), messages.size(), &params, &err);
    crispasr_chat_string_free(reply);
    if (err.code != 0) {
        log(std::string("polish warm-up failed: ") + err.message);
        return;
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    log("polish prompt prefilled in " + std::to_string(elapsed.count()) + " ms");
}

bool LocalLlmPolisher::continueGeneration(void* user)
{
    const auto* self = static_cast<LocalLlmPolisher*>(user);
    return !(self->shouldAbort_ && *self->shouldAbort_ && (*self->shouldAbort_)());
}

std::string LocalLlmPolisher::polish(const std::string& text,
    const std::function<bool()>& shouldAbort)
{
    waitUntilReady(shouldAbort);
    if (shouldAbort && shouldAbort()) throw std::runtime_error("aborted");
    {
        std::lock_guard<std::mutex> stateLock(stateMutex_);
        if (loadState_ == LoadState::Failed) {
            throw std::runtime_error("polish model unavailable: " + stateError_);
        }
    }
    std::lock_guard<std::mutex> lock(modelMutex_);
    if (shouldAbort && shouldAbort()) throw std::runtime_error("aborted");
    ensureLoadedLocked();
    if (shouldAbort && shouldAbort()) throw std::runtime_error("aborted");
    if (!session_) {
        throw std::runtime_error("polish model unavailable: " + loadError_);
    }

    // Long transcripts are polished chunk by chunk: greedy decoding on the
    // small model degrades to a verbatim copy on full-length dictations.
    // The shared prompt prefix stays in the KV cache, so each chunk only
    // pays its own prefill tail and decode.
    const auto chunks = splitTranscriptForPolish(text, kPolishChunkMaxChars);

    struct AbortScope {
        const std::function<bool()>*& slot;
        ~AbortScope() { slot = nullptr; }
    } abortScope { shouldAbort_ };
    shouldAbort_ = &shouldAbort;

    const auto started = std::chrono::steady_clock::now();
    std::string joined;
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        if (shouldAbort && shouldAbort()) {
            throw std::runtime_error("aborted");
        }
        const auto& chunk = chunks[i];
        const auto polishMessages = buildPolishMessages(chunk);
        const auto messages = chatMessages(polishMessages);

        crispasr_chat_generate_params params;
        crispasr_chat_generate_params_default(&params);
        params.max_tokens = polishMaxTokens(chunk);
        params.temperature = 0.0f;
        // A repeat penalty fights the faithful copy this task mostly is.
        params.repeat_penalty = 1.0f;

        crispasr_chat_error err {};
        char* reply = crispasr_chat_generate(
            session_, messages.data(), messages.size(), &params, &err);
        if (!reply) {
            if (err.code == CRISPASR_CHAT_ERR_ABORTED) {
                throw std::runtime_error("aborted");
            }
            throw std::runtime_error(err.message[0] != '\0' ? err.message : "generation failed");
        }
        const std::string raw(reply);
        crispasr_chat_string_free(reply);
        if (logOutput_) {
            log("polish model output [" + std::to_string(i + 1) + "/" +
                std::to_string(chunks.size()) + "]: " + raw);
        }

        const std::string cleaned = cleanPolishedText(raw);
        const std::string polished = preserveMeaningfulPolishAcknowledgment(chunk, cleaned);
        const auto validation = validatePolish(chunk, polished);
        if (!validation.accepted) {
            log("polish chunk rejected (" + validation.reason + "), keeping raw text: "
                + chunk.substr(0, 24));
            joined += chunk;
        } else {
            joined += polished;
        }
    }

    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    log("polish generated in " + std::to_string(elapsed.count()) + " ms, chunks=" +
        std::to_string(chunks.size()));
    if (joined == text) {
        log("polish made no changes");
    }
    return joined;
}

}  // namespace echoflow
