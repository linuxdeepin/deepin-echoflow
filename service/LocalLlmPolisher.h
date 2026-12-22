// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef ECHOFLOW_LOCAL_LLM_POLISHER_H
#define ECHOFLOW_LOCAL_LLM_POLISHER_H

#include "Interfaces.h"

#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

struct crispasr_chat_session;

namespace echoflow {

// Rewrites transcripts with a small GGUF chat model through CrispASR's
// in-process chat ABI. Keep crispasr_chat.h usage isolated to this class.
class LocalLlmPolisher : public ITextPolisher {
public:
    // logOutput writes the model's raw reply to the log for prompt tuning.
    LocalLlmPolisher(std::string modelPath, int threads, bool logOutput = false);
    ~LocalLlmPolisher() override;

    // Loads the model on a background thread so the first dictation does not
    // pay the load cost. waitUntilReady() lets queued polish work wait for
    // this initialization without spending its generation timeout.
    void preload();
    void waitUntilReady(const std::function<bool()>& shouldAbort) override;
    bool isPermanentlyUnavailable() const override;

    std::string polish(const std::string& text,
        const std::function<bool()>& shouldAbort) override;

private:
    enum class LoadState { NotStarted, Loading, Ready, Failed };

    static bool continueGeneration(void* user);
    void ensureLoadedLocked();
    void warmUpLocked();

    std::string modelPath_;
    int threads_;
    bool logOutput_;

    // modelMutex_ serializes model loading and generation. stateMutex_ only
    // guards short state transitions so waiters can time out while native model
    // loading is in progress.
    std::mutex modelMutex_;
    mutable std::mutex stateMutex_;
    std::condition_variable readyCondition_;
    crispasr_chat_session* session_ = nullptr;
    bool loadAttempted_ = false;
    LoadState loadState_ = LoadState::NotStarted;
    std::string loadError_;
    std::string stateError_;
    // Only read by continueGeneration() on the thread running polish().
    const std::function<bool()>* shouldAbort_ = nullptr;

    std::thread preloadThread_;
};

}  // namespace echoflow

#endif
