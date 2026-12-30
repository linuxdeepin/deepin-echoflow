// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef ECHOFLOW_FEATURE_STATE_H
#define ECHOFLOW_FEATURE_STATE_H

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

namespace echoflow {

inline std::filesystem::path featureStatePath()
{
    const char *configHome = std::getenv("XDG_CONFIG_HOME");
    const char *home = std::getenv("HOME");
    const auto root = configHome && configHome[0] == '/'
        ? std::filesystem::path(configHome)
        : std::filesystem::path(home && home[0] ? home : "/tmp") / ".config";
    return root / "deepin" / "deepin-echoflow" / "feature-enabled";
}

// A missing state file preserves the pre-Dock behavior: EchoFlow is enabled.
inline bool isFeatureEnabled()
{
    std::ifstream state(featureStatePath());
    if (!state) {
        return true;
    }
    std::string value;
    std::getline(state, value);
    return value != "0" && value != "false" && value != "disabled";
}

// Write the feature-enabled state file atomically.
// Uses pure C++ stdlib (no Qt) because this header is included by the
// fcitx addon which has no Qt dependency.  Mirrors the write semantics
// of EchoFlowDockPlugin::writeFeatureState() in the dock plugin.
inline bool setFeatureEnabled(bool enabled)
{
    const auto path = featureStatePath();
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
        return false;
    }
    const std::string tmpPath = path.string() + ".tmp." + std::to_string(::getpid());
    {
        std::ofstream out(tmpPath, std::ios::trunc);
        if (!out) {
            return false;
        }
        out << (enabled ? "1\n" : "0\n");
        if (!out) {
            return false;
        }
    }
    std::filesystem::rename(tmpPath, path, ec);
    return !ec;
}

} // namespace echoflow

#endif
