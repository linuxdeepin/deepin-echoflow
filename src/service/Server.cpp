// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "Server.h"

#include "SingleInstance.h"
#include "log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace echoflow {

namespace {

std::atomic<bool> shutdownRequested{false};
static_assert(std::atomic<bool>::is_always_lock_free);

void requestShutdown(int)
{
    shutdownRequested.store(true, std::memory_order_relaxed);
}

constexpr std::array<const char*, 16> kAllowedCommands = {
    "FOCUS", "REFOCUS", "CARET", "BLUR", "CTRL_DOWN", "TYPED", "CANCEL", "STATUS", "START", "STOP",
    "START_KEY_HOLD", "START_HANDS_FREE", "STOP_KEY", "START_MOUSE", "STOP_MOUSE", "CANCEL_MOUSE"};

std::string trim(const std::string& value)
{
    auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::string upper(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    return value;
}

bool isAllowed(const std::string& command)
{
    std::string trimmed = trim(command);
    auto space = trimmed.find(' ');
    std::string verb = upper(space == std::string::npos ? trimmed : trimmed.substr(0, space));
    return std::find(kAllowedCommands.begin(), kAllowedCommands.end(), verb) != kAllowedCommands.end();
}

// Focus, caret, typing reports and STATUS polls arrive continuously; logging
// every one would bury the session commands that explain a cancelled commit.
bool isSessionCommand(const std::string& verb)
{
    return verb != "FOCUS" && verb != "REFOCUS" && verb != "CARET" && verb != "TYPED"
        && verb != "STATUS";
}

int systemdActivationSocket()
{
    const char* pidValue = std::getenv("LISTEN_PID");
    const char* fdsValue = std::getenv("LISTEN_FDS");
    if (!pidValue || !fdsValue || std::strtol(pidValue, nullptr, 10) != getpid()
        || std::strtol(fdsValue, nullptr, 10) != 1) {
        return -1;
    }
    unsetenv("LISTEN_PID");
    unsetenv("LISTEN_FDS");
    constexpr int fd = 3;
    int type = 0;
    socklen_t typeSize = sizeof(type);
    if (getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &typeSize) != 0
        || type != SOCK_DGRAM) {
        return -1;
    }
    return fd;
}

std::chrono::milliseconds idleTimeout()
{
    constexpr long kDefaultTimeoutMs = 10 * 60 * 1000;
    const char* value = std::getenv("ECHOFLOW_IDLE_TIMEOUT_MS");
    if (!value || !*value) {
        return std::chrono::milliseconds(kDefaultTimeoutMs);
    }
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    return end != value && *end == '\0' && parsed > 0
        ? std::chrono::milliseconds(parsed) : std::chrono::milliseconds(kDefaultTimeoutMs);
}

bool isActivityCommand(const std::string& verb)
{
    return verb == "START" || verb == "STOP" || verb == "CTRL_DOWN" || verb == "CANCEL"
        || verb == "START_KEY_HOLD" || verb == "START_HANDS_FREE" || verb == "STOP_KEY"
        || verb == "START_MOUSE" || verb == "STOP_MOUSE" || verb == "CANCEL_MOUSE";
}

}  // namespace

Server::Server(Config cfg, VoiceSession& session, std::optional<ConfigFileSnapshot> startupConfig)
    : cfg_(std::move(cfg))
    , session_(session)
    , startupConfig_(std::move(startupConfig))
{
}

int Server::run()
{
    const int activationFd = systemdActivationSocket();
    if (activationFd < 0) {
        log("service must be started by deepin-echoflow.socket activation");
        return 1;
    }
    return run(activationFd, controlSocketPath(cfg_));
}

int Server::run(int activationFd, const std::filesystem::path& serverPath)
{
    struct sigaction action {};
    action.sa_handler = requestShutdown;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGTERM, &action, nullptr) != 0 || sigaction(SIGINT, &action, nullptr) != 0) {
        log(std::string("install shutdown handler failed: ") + std::strerror(errno));
        return 1;
    }
    SingleInstanceGuard instance;
    std::string error;
    if (!instance.acquire(serverPath, &error)) {
        log(error);
        return 1;
    }
    if (startupConfig_ && startupConfig_->changed()) {
        // Leave the pending wakeup datagrams queued for the next activation.
        log("settings changed during service startup; exiting before processing commands");
        return 0;
    }
    const int fd = instance.fd();
    log("deepin-echoflow service listening on " + serverPath.string());

    using Clock = std::chrono::steady_clock;
    const auto timeout = idleTimeout();
    auto lastActivity = Clock::now();
    auto lastState = session_.state();
    bool reloadSettings = false;
    std::optional<Config> pendingRuntimeSettings;
    char buf[4096];
    while (!shutdownRequested.load(std::memory_order_relaxed)) {
        const auto now = Clock::now();
        const auto state = session_.state();
        if (state != lastState) {
            if (state == SessionState::Idle) {
                lastActivity = now;
            }
            lastState = state;
        }
        if (reloadSettings && state == SessionState::Idle) {
            return 0;
        }
        if (state == SessionState::Idle && pendingRuntimeSettings) {
            session_.applyRuntimeSettings(*pendingRuntimeSettings);
            pendingRuntimeSettings.reset();
        }
        if (state == SessionState::Idle && now - lastActivity >= timeout) {
            log("service idle timeout reached; exiting normally");
            return 0;
        }

        int waitMs = 1000;
        if (state == SessionState::Idle) {
            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                timeout - (now - lastActivity));
            waitMs = static_cast<int>(std::max<long long>(0,
                std::min<long long>(remaining.count(), waitMs)));
        }
        pollfd watched[2] = {{fd, POLLIN, 0}, {activationFd, POLLIN, 0}};
        const int ready = poll(watched, 2, waitMs);
        if (ready < 0) {
            if (errno == EINTR) {
                continue;
            }
            log(std::string("poll failed: ") + std::strerror(errno));
            continue;
        }
        if (ready == 0) {
            continue;
        }

        for (const auto& source : watched) {
            if (shutdownRequested.load(std::memory_order_relaxed)) break;
            if (!(source.revents & POLLIN)) {
                continue;
            }
            if (reloadSettings && session_.state() == SessionState::Idle) {
                return 0;
            }
            sockaddr_un peer {};
            socklen_t peerLen = sizeof(peer);
            const ssize_t n = recvfrom(source.fd, buf, sizeof(buf) - 1, 0,
                reinterpret_cast<sockaddr*>(&peer), &peerLen);
            if (n <= 0) {
                continue;
            }
            buf[n] = '\0';
            std::string command = trim(std::string(buf, n));
            auto space = command.find(' ');
            std::string verb = upper(space == std::string::npos ? command : command.substr(0, space));
            if (isSessionCommand(verb)) {
                log("control command: " + command);
            }
            bool releaseModels = false;
            std::string reply;
            if (source.fd == fd && verb == "RELEASE_MODELS") {
                releaseModels = session_.state() == SessionState::Idle;
                reply = releaseModels ? "OK\n" : "BUSY\n";
            } else if (source.fd == fd && verb == "RELOAD_SETTINGS") {
                reloadSettings = true;
                reply = "OK\n";
            } else if (source.fd == fd && verb == "SET_INPUT_SOURCE") {
                const std::string sourceName = space == std::string::npos
                    ? std::string() : trim(command.substr(space + 1));
                try {
                    if (session_.state() == SessionState::Idle) {
                        reply = session_.setInputSource(sourceName) + "\n";
                    } else {
                        Config pending = startupConfig_ ? startupConfig_->loadCurrent() : cfg_;
                        pending.pwRecord.source = sourceName;
                        pendingRuntimeSettings = std::move(pending);
                        reply = "QUEUED\n";
                    }
                } catch (const std::exception& error) {
                    log(std::string("input source update rejected: ") + error.what());
                    reply = "ERR invalid-settings\n";
                }
            } else if (source.fd == fd && verb == "APPLY_RUNTIME_SETTINGS") {
                try {
                    const Config updated = startupConfig_ ? startupConfig_->loadCurrent() : cfg_;
                    if (session_.state() == SessionState::Idle) {
                        reply = session_.applyRuntimeSettings(updated) + "\n";
                    } else {
                        pendingRuntimeSettings = updated;
                        reply = "QUEUED\n";
                    }
                } catch (const std::exception& error) {
                    log(std::string("runtime settings update rejected: ") + error.what());
                    reply = "ERR invalid-settings\n";
                }
            } else {
                reply = isAllowed(command) ? session_.handleCommand(command) + "\n"
                                           : "ERR unknown-command\n";
            }
            if (peerLen > 0) {
                sendto(source.fd, reply.data(), reply.size(), 0,
                    reinterpret_cast<sockaddr*>(&peer), peerLen);
            }
            const auto after = session_.state();
            if (releaseModels || (reloadSettings && after == SessionState::Idle)) {
                // Exit before accepting another recording. The model lock is released
                // by main only after the voice session and its model owners are destroyed.
                return 0;
            }
            if (after != lastState) {
                if (after == SessionState::Idle) {
                    lastActivity = Clock::now();
                }
                lastState = after;
            } else if (after == SessionState::Idle && isActivityCommand(verb)) {
                lastActivity = Clock::now();
            }
        }
    }
    log("service shutdown requested; cleaning up voice session");
    return 0;
}

}  // namespace echoflow
