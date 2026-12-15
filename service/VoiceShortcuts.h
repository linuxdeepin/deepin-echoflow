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

enum class VoiceShortcut : unsigned {
    None = 0,
    RightCtrl = 1,
    RightAlt = 2,
    Both = 3,
    LeftCtrl = 4,
    LeftAlt = 8,
    LeftShift = 16,
    RightShift = 32,
    LeftSuper = 64,
    RightSuper = 128,
};

struct VoiceShortcutChoice {
    VoiceShortcut shortcut;
    const char *id;
};

inline constexpr std::array<VoiceShortcutChoice, 10> kVoiceShortcutChoices{{
    {VoiceShortcut::None, "none"},
    {VoiceShortcut::RightCtrl, "right_ctrl"},
    {VoiceShortcut::RightAlt, "right_alt"},
    {VoiceShortcut::Both, "right_ctrl_alt"},
    {VoiceShortcut::LeftCtrl, "left_ctrl"},
    {VoiceShortcut::LeftAlt, "left_alt"},
    {VoiceShortcut::LeftShift, "left_shift"},
    {VoiceShortcut::RightShift, "right_shift"},
    {VoiceShortcut::LeftSuper, "left_super"},
    {VoiceShortcut::RightSuper, "right_super"},
}};

inline unsigned shortcutModifiers(VoiceShortcut shortcut)
{
    return static_cast<unsigned>(shortcut) & 255u;
}

inline unsigned shortcutKey(VoiceShortcut shortcut)
{
    return static_cast<unsigned>(shortcut) >> 8;
}

inline VoiceShortcut makeVoiceShortcut(unsigned modifiers, unsigned key = 0)
{
    return static_cast<VoiceShortcut>((key << 8) | modifiers);
}

inline std::string voiceShortcutId(VoiceShortcut shortcut)
{
    for (const auto &choice : kVoiceShortcutChoices) {
        if (choice.shortcut == shortcut) return choice.id;
    }
    return "combo_" + std::to_string(shortcutModifiers(shortcut)) + "_" + std::to_string(shortcutKey(shortcut));
}

inline std::filesystem::path shortcutCaptureRequestPath(const std::filesystem::path &runtime)
{
    return runtime / "deepin-echoflow-shortcut-capture";
}

inline constexpr const char* kKeyboardHoldKey = "basic.interaction.keyboard_hold";
inline constexpr const char* kKeyboardHandsFreeKey = "basic.interaction.keyboard_hands_free";
inline constexpr const char* kGlobalWakeupKey = "basic.interaction.global_wakeup";

inline constexpr unsigned kFirstFunctionKey = 0xffbe;
inline constexpr unsigned kLastFunctionKey = 0xffe0;

inline bool isFunctionShortcutKey(unsigned key)
{
    return key >= kFirstFunctionKey && key <= kLastFunctionKey;
}

inline bool isShortcutKey(unsigned key)
{
    return (key >= ' ' && key <= '~') || isFunctionShortcutKey(key);
}

inline VoiceShortcut voiceShortcutFromId(std::string_view id, VoiceShortcut fallback)
{
    for (const auto &choice : kVoiceShortcutChoices) {
        if (id == choice.id) return choice.shortcut;
    }
    if (id.substr(0, 6) != "combo_") return fallback;
    id.remove_prefix(6);
    const auto separator = id.find('_');
    if (separator == id.npos) return fallback;
    unsigned modifiers = 0, key = 0;
    const auto first = std::from_chars(id.data(), id.data() + separator, modifiers);
    const auto second = std::from_chars(id.data() + separator + 1, id.data() + id.size(), key);
    if (first.ec != std::errc() || first.ptr != id.data() + separator
        || second.ec != std::errc() || second.ptr != id.data() + id.size()
        || modifiers > 255 || (!modifiers && !isFunctionShortcutKey(key))
        || (key && !isShortcutKey(key))) return fallback;
    return makeVoiceShortcut(modifiers, key);
}

inline bool voiceShortcutsConflict(VoiceShortcut a, VoiceShortcut b)
{
    if (a == VoiceShortcut::None || b == VoiceShortcut::None) return false;
    if (a == b) return true;
    const auto am = shortcutModifiers(a), bm = shortcutModifiers(b);
    return (shortcutKey(a) == 0 && (am & bm) == am)
        || (shortcutKey(b) == 0 && (am & bm) == bm);
}

struct VoiceShortcuts {
    VoiceShortcut hold = VoiceShortcut::RightCtrl;
    VoiceShortcut handsFree = VoiceShortcut::None;
    bool globalWakeup = true;
};

inline bool usesModifier(VoiceShortcuts shortcuts, VoiceShortcut modifier)
{
    const auto bit = static_cast<unsigned>(modifier);
    return (static_cast<unsigned>(shortcuts.hold) & bit)
            || (static_cast<unsigned>(shortcuts.handsFree) & bit);
}

inline bool usesRightAlt(VoiceShortcuts shortcuts)
{
    return usesModifier(shortcuts, VoiceShortcut::RightAlt);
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
        } else if (section == "[basic.interaction.global_wakeup]") {
            shortcuts.globalWakeup = id != "false" && id != "0";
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
