// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "VoiceShortcuts.h"

#include <fcitx-utils/key.h>
#include <optional>
#include <map>
#include <vector>

namespace echoflow {

inline VoiceShortcut shortcutModifierFromKeySym(fcitx::KeySym sym)
{
    switch (sym) {
    case FcitxKey_Control_L: return VoiceShortcut::LeftCtrl;
    case FcitxKey_Control_R: return VoiceShortcut::RightCtrl;
    case FcitxKey_Alt_L: return VoiceShortcut::LeftAlt;
    case FcitxKey_Alt_R:
    case FcitxKey_ISO_Level3_Shift: return VoiceShortcut::RightAlt;
    case FcitxKey_Shift_L: return VoiceShortcut::LeftShift;
    case FcitxKey_Shift_R: return VoiceShortcut::RightShift;
    case FcitxKey_Super_L: return VoiceShortcut::LeftSuper;
    case FcitxKey_Super_R: return VoiceShortcut::RightSuper;
    default: return VoiceShortcut::None;
    }
}

inline std::optional<VoiceShortcut> shortcutFromKeySym(unsigned modifiers, fcitx::KeySym sym)
{
    auto key = static_cast<unsigned>(sym);
    if (key >= 'A' && key <= 'Z') key += 'a' - 'A';
    if (!isShortcutKey(key) || (!modifiers && !isFunctionShortcutKey(key))) return std::nullopt;
    return makeVoiceShortcut(modifiers, key);
}


inline bool isShortcutCaptureEditKey(fcitx::KeySym sym, bool hasModifiers)
{
    return sym == FcitxKey_Escape
        || ((sym == FcitxKey_BackSpace || sym == FcitxKey_Delete) && !hasModifiers);
}

// X11 clients can deliver auto-repeat as a release immediately followed by a press.
class ShortcutReleaseDebouncer {
public:
    static constexpr std::uint64_t kDelayUsec = 80000;
    struct Release {
        int key;
        std::uint64_t request;
        std::uint64_t deadline;
    };

    void release(int key, std::uint64_t request, std::uint64_t now) {
        pending_[key] = {key, request, now + kDelayUsec};
    }

    bool press(int key) { return pending_.erase(key) != 0; }

    std::vector<Release> takeExpired(std::uint64_t now) {
        std::vector<Release> expired;
        for (auto it = pending_.begin(); it != pending_.end();) {
            if (it->second.deadline <= now) {
                expired.push_back(it->second);
                it = pending_.erase(it);
            } else {
                ++it;
            }
        }
        return expired;
    }

    std::optional<std::uint64_t> nextDeadline() const {
        std::optional<std::uint64_t> next;
        for (const auto &item : pending_) {
            if (!next || item.second.deadline < *next) next = item.second.deadline;
        }
        return next;
    }

    std::vector<Release> clear() {
        std::vector<Release> releases;
        for (const auto &item : pending_) releases.push_back(item.second);
        pending_.clear();
        return releases;
    }

private:
    std::map<int, Release> pending_;
};

class ShortcutCaptureState {
public:
    void reset() { held_ = seen_ = 0; }

    bool hasModifiers() const { return held_ != 0; }

    void press(VoiceShortcut modifier)
    {
        held_ |= static_cast<unsigned>(modifier);
        seen_ |= static_cast<unsigned>(modifier);
    }

    std::optional<VoiceShortcut> release(VoiceShortcut modifier)
    {
        const auto bit = static_cast<unsigned>(modifier);
        if (!(held_ & bit)) return std::nullopt;
        held_ &= ~bit;
        if (held_ || !seen_) return std::nullopt;
        const auto result = makeVoiceShortcut(seen_);
        reset();
        return result;
    }

    std::optional<VoiceShortcut> key(fcitx::KeySym sym) const
    {
        return shortcutFromKeySym(held_, sym);
    }

private:
    unsigned held_ = 0;
    unsigned seen_ = 0;
};

} // namespace echoflow
