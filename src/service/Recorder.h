// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef ECHOFLOW_RECORDER_H
#define ECHOFLOW_RECORDER_H

#include "Config.h"
#include "Interfaces.h"

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <filesystem>
#include <string>
#include <sys/types.h>
#include <vector>

namespace echoflow {

std::vector<std::string> buildPipeWireRecordArgs(const PipeWireRecordConfig& cfg,
                                                 const std::string& outputPath);
std::vector<std::string> buildPipeWireLiveRecordArgs(const Config& cfg);

enum class InputSourceStatus { Available, Unavailable, Unknown };
InputSourceStatus queryInputSourceStatus(const std::string& configuredSource);

class PipeWireRecorder : public IRecorder {
public:
    explicit PipeWireRecorder(Config cfg);
    ~PipeWireRecorder() override;
    void start() override;
    std::filesystem::path stop() override;
    void setAudioLevelCallback(std::function<void(const AudioLevelFrame&)> callback) override;
    void setInputSource(const std::string& source) override;
    void applyRuntimeSettings(const Config& config) override;

private:
    void monitorLevels(std::filesystem::path path);
    void stopLevelMonitor();

    std::thread levelThread_;
    std::mutex levelMutex_;
    std::condition_variable levelCondition_;
    bool levelStopped_ = true;
    std::function<void(const AudioLevelFrame&)> audioLevelCallback_;
    Config cfg_;
    pid_t child_ = -1;
    std::filesystem::path path_;
    std::chrono::steady_clock::time_point startedAt_;
};

}  // namespace echoflow

#endif
