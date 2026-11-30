// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "ProjectPaths.h"

#include <array>
#include <charconv>
#include <csignal>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

namespace echoflow {

enum class VoiceShortcut : unsigned { None = 0, RightCtrl = 1, RightAlt = 2, Both = 3 };

inline constexpr std::array<const char*, 4> kVoiceShortcutIds{
    "none", "right_ctrl", "right_alt", "right_ctrl_alt"};

inline constexpr const char* kKeyboardHoldKey = "basic.interaction.keyboard_hold";
inline constexpr const char* kKeyboardHandsFreeKey = "basic.interaction.keyboard_hands_free";

inline VoiceShortcut voiceShortcutFromId(std::string_view id, VoiceShortcut fallback)
{
    for (unsigned i = 0; i < kVoiceShortcutIds.size(); ++i) {
        if (id == kVoiceShortcutIds[i]) return static_cast<VoiceShortcut>(i);
    }
    return fallback;
}

struct VoiceShortcuts {
    VoiceShortcut hold = VoiceShortcut::RightCtrl;
    VoiceShortcut handsFree = VoiceShortcut::None;
};

inline bool usesRightAlt(VoiceShortcuts shortcuts)
{
    return shortcuts.hold == VoiceShortcut::RightAlt || shortcuts.hold == VoiceShortcut::Both
        || shortcuts.handsFree == VoiceShortcut::RightAlt
        || shortcuts.handsFree == VoiceShortcut::Both;
}

inline VoiceShortcuts readVoiceShortcuts(const std::filesystem::path& path)
{
    VoiceShortcuts shortcuts;
    std::ifstream input(path);
    std::string line;
    std::string section;
    const auto trim = [](std::string_view value) {
        const auto first = value.find_first_not_of(" \t\r");
        if (first == std::string_view::npos) return std::string_view();
        return value.substr(first, value.find_last_not_of(" \t\r") - first + 1);
    };
    while (std::getline(input, line)) {
        const auto value = trim(line);
        if (!value.empty() && value.front() == '[') {
            section = value;
            continue;
        }
        const auto equal = value.find('=');
        if (equal == std::string_view::npos || trim(value.substr(0, equal)) != "value") continue;
        const auto id = trim(value.substr(equal + 1));
        if (section == "[basic.interaction.keyboard_hold]") {
            shortcuts.hold = voiceShortcutFromId(id, VoiceShortcut::RightCtrl);
        } else if (section == "[basic.interaction.keyboard_hands_free]") {
            shortcuts.handsFree = voiceShortcutFromId(id, VoiceShortcut::None);
        }
    }
    if (shortcuts.hold == shortcuts.handsFree) shortcuts.handsFree = VoiceShortcut::None;
    return shortcuts;
}

// A UI started with --config publishes its path for the independently loaded addon.
inline std::filesystem::path voiceShortcutOverridePath(const std::filesystem::path& runtime)
{
    return runtime / ("deepin-echoflow-shortcuts-" + std::to_string(getuid()) + ".confpath");
}

inline VoiceShortcuts readSessionVoiceShortcuts(const std::filesystem::path& runtime)
{
    const auto override = voiceShortcutOverridePath(runtime);
    const int fd = open(override.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd >= 0) {
        struct stat info {};
        char buffer[8192];
        const auto size = fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_uid == getuid()
            ? read(fd, buffer, sizeof(buffer)) : -1;
        close(fd);
        if (size > 0 && size < static_cast<ssize_t>(sizeof(buffer))) {
            const std::string_view content(buffer, size);
            const auto newline = content.find('\n');
            if (newline != content.npos) {
                pid_t owner = 0;
                const auto end = content.data() + newline;
                const auto parsed = std::from_chars(content.data(), end, owner);
                const auto path = content.substr(newline + 1);
                if (parsed.ec == std::errc() && parsed.ptr == end && owner > 0
                    && kill(owner, 0) == 0 && !path.empty() && path.front() == '/'
                    && path.find('\0') == path.npos) {
                    return readVoiceShortcuts(std::filesystem::path(path));
                }
            }
        }
    }
    return readVoiceShortcuts(defaultProjectConfigPath());
}

} // namespace echoflow
