// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef ECHOFLOW_SERVER_H
#define ECHOFLOW_SERVER_H

#include "Config.h"
#include "VoiceSession.h"

#include <optional>

struct sd_bus;
struct sd_bus_slot;

namespace echoflow {

class Server {
public:
    Server(Config cfg, VoiceSession& session,
           std::optional<ConfigFileSnapshot> startupConfig = std::nullopt);
    ~Server();
    int run();
    int run(int activationFd, const std::filesystem::path& serverPath);
    void cancelSessionForSuspend();

private:
    Config cfg_;
    VoiceSession& session_;
    std::optional<ConfigFileSnapshot> startupConfig_;
    sd_bus* systemBus_ = nullptr;
    sd_bus_slot* suspendSlot_ = nullptr;
    bool setupSuspendMonitor();
    void teardownSuspendMonitor();
};

}  // namespace echoflow

#endif
