// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef ECHOFLOW_FEATURE_STATE_H
#define ECHOFLOW_FEATURE_STATE_H

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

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

} // namespace echoflow

#endif
