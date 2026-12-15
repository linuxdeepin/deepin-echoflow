// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "VoiceShortcuts.h"
#include <charconv>
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <filesystem>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <string>
#include <string_view>
#include <sys/types.h>

namespace echoflow {
struct ShortcutCaptureRequest {
    pid_t owner = 0;
    std::string token;
    std::string target;
};

inline bool parseShortcutCaptureRequest(std::string_view text, ShortcutCaptureRequest *result) {
    const auto first = text.find(' ');
    const auto second = first == text.npos ? text.npos : text.find(' ', first + 1);
    if (first == text.npos || second == text.npos) return false;
    pid_t owner = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + first, owner);
    const auto token = text.substr(first + 1, second - first - 1);
    const auto target = text.substr(second + 1);
    if (parsed.ec != std::errc() || parsed.ptr != text.data() + first || owner <= 0
        || token.size() != 32 || (target != kKeyboardHoldKey && target != kKeyboardHandsFreeKey)) return false;
    for (const char c : token) if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    if (result) *result = {owner, std::string(token), std::string(target)};
    return true;
}

inline bool readShortcutCaptureRequest(const std::filesystem::path &path, ShortcutCaptureRequest *request,
                                       bool consume = false, std::string_view expectedToken = {}) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat info {};
    char buffer[192]{};
    const auto size = fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_uid == getuid()
        ? read(fd, buffer, sizeof(buffer) - 1) : -1;
    close(fd);
    ShortcutCaptureRequest parsed;
    if (size <= 0 || !parseShortcutCaptureRequest(std::string_view(buffer, size), &parsed)) return false;
    struct stat current {};
    const bool sameFile = lstat(path.c_str(), &current) == 0 && current.st_dev == info.st_dev
        && current.st_ino == info.st_ino;
    if (kill(parsed.owner, 0) != 0 && errno == ESRCH) {
        if (sameFile) unlink(path.c_str());
        return false;
    }
    if (!expectedToken.empty() && parsed.token != expectedToken) return false;
    if (consume && (!sameFile || unlink(path.c_str()) != 0)) return false;
    if (request) *request = std::move(parsed);
    return true;
}
} // namespace echoflow
