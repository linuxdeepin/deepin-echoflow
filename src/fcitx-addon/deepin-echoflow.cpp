// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "CommandClient.h"
#include "CommitSocket.h"
#include "common/FeatureState.h"
#include "ProjectPaths.h"
#include "ShortcutKeys.h"
#include "ShortcutCaptureRequest.h"
#include "VoiceInputPolicy.h"
#include "VoicePreedit.h"
#include "VoiceShortcuts.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <fcntl.h>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <fcitx-utils/capabilityflags.h>
#include <fcitx-utils/event.h>
#include <fcitx-utils/eventloopinterface.h>
#include <fcitx-utils/handlertable.h>
#include <fcitx-utils/key.h>
#include <fcitx-utils/log.h>
#include <fcitx-utils/rect.h>
#include <fcitx-utils/utf8.h>
#include <fcitx/action.h>
#include <fcitx/addonfactory.h>
#include <fcitx/addonmanager.h>
#include <fcitx/inputcontext.h>
#include <fcitx/inputcontextmanager.h>
#include <fcitx/instance.h>
#include <fcitx/userinterfacemanager.h>

namespace {

constexpr const char *kCommitSocketName = "deepin-echoflow-fcitx.sock";
constexpr size_t kMaxMessageSize = 65536;
constexpr uint64_t kCommitSocketRetryUsec = 100000;
// Chromium blurs and refocuses its input context several times right after a
// click; focus reports within this window of a program's first focus still
// count as that first focus, so the one-per-program hint is not lost to churn.
constexpr int64_t kFocusChurnWindowMs = 500;
// A FocusOut whose FocusIn lands on the same program within this window is
// the same churn, not a real switch: the BLUR that would discard a live
// recording or a finished transcript is dropped. A different program taking
// focus fires the BLUR at once; focus going nowhere fires it on timeout.
constexpr int64_t kBlurDebounceMs = 500;
constexpr uint64_t kChordWaitUsec = 180000;
using echoflow::VoiceShortcut;

bool isUsableRuntimeDirectory(const std::string &path) {
    struct stat st {};
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode) &&
           access(path.c_str(), W_OK | X_OK) == 0;
}

std::string runtimeDir() {
    std::string runUserDir = "/run/user/" + std::to_string(getuid());
    if (isUsableRuntimeDirectory(runUserDir)) {
        return runUserDir;
    }
    if (const char *runtime = std::getenv("XDG_RUNTIME_DIR")) {
        if (runtime[0] != '\0' && isUsableRuntimeDirectory(runtime)) {
            return runtime;
        }
    }
    return "/tmp";
}

std::string commitSocketPath() { return runtimeDir() + "/" + kCommitSocketName; }

bool sendControlCommand(std::string_view command, bool wakeup = false) {
    return echoflow::sendAddonCommand(runtimeDir(), wakeup
        ? echoflow::CommandChannel::Wakeup : echoflow::CommandChannel::Control, command);
}

bool sendFocusCommand(std::string_view command) {
    return echoflow::sendAddonCommand(runtimeDir(), echoflow::CommandChannel::Ui, command);
}

bool readShortcutCaptureRequest(echoflow::ShortcutCaptureRequest *request,
                                bool consume = false, std::string_view expectedToken = {}) {
    return echoflow::readShortcutCaptureRequest(echoflow::shortcutCaptureRequestPath(runtimeDir()),
                                                request, consume, expectedToken);
}

struct Request {
    enum class Type { Commit, Preedit, ClearPreedit, BeginVoice, Recording, Finishing, HoldEnd, CancelVoice, Ping };
    Type type = Type::Commit;
    std::uint64_t generation = 0;
    std::uint64_t revision = 0;
    std::string text;
    std::uint64_t keyboardRequest = 0;
    bool mouseHold = false;
};

bool parseGeneration(const std::string& value, std::uint64_t* generation)
{
    if (value.empty()) return false;
    try {
        size_t consumed = 0;
        const auto parsed = std::stoull(value, &consumed);
        if (consumed != value.size() || parsed == 0) return false;
        *generation = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

Request parseRequest(const std::string &message) {
    if (message.empty() || message == "PING" || message == "PING\n") {
        return {Request::Type::Ping, 0, 0, {}};
    }
    const auto newline = message.find('\n');
    const std::string header = message.substr(0, newline);
    const std::string payload = newline == std::string::npos
        ? std::string() : message.substr(newline + 1);
    const auto space = header.find(' ');
    const std::string verb = header.substr(0, space);
    if (verb == "COMMIT" || verb == "PREEDIT" || verb == "CLEAR_PREEDIT"
        || verb == "VOICE_BEGIN" || verb == "VOICE_RECORDING" || verb == "VOICE_FINISHING"
        || verb == "VOICE_HOLD_END" || verb == "VOICE_CANCEL") {
        Request request;
        request.type = verb == "COMMIT" ? Request::Type::Commit
            : verb == "PREEDIT" ? Request::Type::Preedit
            : verb == "CLEAR_PREEDIT" ? Request::Type::ClearPreedit
            : verb == "VOICE_BEGIN" ? Request::Type::BeginVoice
            : verb == "VOICE_RECORDING" ? Request::Type::Recording
            : verb == "VOICE_FINISHING" ? Request::Type::Finishing
            : verb == "VOICE_HOLD_END" ? Request::Type::HoldEnd
            : Request::Type::CancelVoice;
        if (space != std::string::npos) {
            const std::string arguments = header.substr(space + 1);
            const auto secondSpace = arguments.find(' ');
            const std::string generation = arguments.substr(0, secondSpace);
            if (!parseGeneration(generation, &request.generation)) return {};
            if (secondSpace != std::string::npos) {
                const auto extra = arguments.substr(secondSpace + 1);
                if (verb == "VOICE_BEGIN") {
                    if (extra == "MOUSE") {
                        request.mouseHold = true;
                    } else if (!parseGeneration(extra, &request.keyboardRequest)) {
                        return {};
                    }
                } else if (verb != "PREEDIT" || !parseGeneration(extra, &request.revision)) {
                    return {};
                }
            }
        }
        if (request.type == Request::Type::BeginVoice || request.type == Request::Type::Recording
            || request.type == Request::Type::Finishing || request.type == Request::Type::CancelVoice) {
            if (space == std::string::npos || newline == std::string::npos) return {};
        }
        request.text = payload;
        return request;
    }
    return {Request::Type::Commit, 0, 0, message};
}

class EchoFlow final : public fcitx::AddonInstance {
public:
    explicit EchoFlow(fcitx::AddonManager *manager)
        : instance_(manager->instance()) {
        blurTimer_ = instance_->eventLoop().addTimeEvent(
            CLOCK_MONOTONIC, fcitx::now(CLOCK_MONOTONIC) / 1000, 1,
            [this](fcitx::EventSourceTime *, uint64_t) {
                if (featureEnabled()) firePendingBlur();
                return true;
            });
        blurTimer_->setEnabled(false);
        chordTimer_ = instance_->eventLoop().addTimeEvent(
            CLOCK_MONOTONIC, fcitx::now(CLOCK_MONOTONIC), 0,
            [this](fcitx::EventSourceTime *timer, uint64_t) {
                timer->setEnabled(false);
                startShortcut(deferredShortcut_);
                deferredShortcut_ = VoiceShortcut::None;
                return true;
            });
        chordTimer_->setEnabled(false);
        shortcutReleaseTimer_ = instance_->eventLoop().addTimeEvent(
            CLOCK_MONOTONIC, fcitx::now(CLOCK_MONOTONIC), 0,
            [this](fcitx::EventSourceTime *, uint64_t) {
                if (!featureEnabled()) {
                    disableVoiceInput();
                    return true;
                }
                for (const auto &release : shortcutReleases_.takeExpired(fcitx::now(CLOCK_MONOTONIC))) {
                    consumedShortcutKeys_.erase(release.key);
                    shortcutHoldRequests_.erase(release.key);
                    if (release.request && holdRequest_ == release.request) {
                        sendControlCommand("STOP_KEY " + std::to_string(holdRequest_), true);
                        holdRequest_ = 0;
                        boundHoldRequest_ = 0;
                        mouseHoldPending_ = false;
                        if (holdActive_) {
                            handsFreeFinalizing_ = true;
                            holdActive_ = false;
                        }
                    }
                }
                if (!pressedShortcuts_ && !holdRequest_ && consumedShortcutKeys_.empty()) {
                    shortcutTriggered_ = false;
                    keyboardGestureContext_ = nullptr;
                }
                updateShortcutReleaseTimer();
                return true;
            });
        shortcutReleaseTimer_->setEnabled(false);
        if (!setupCommitSocket()) {
            commitSocketTimer_ = instance_->eventLoop().addTimeEvent(
                CLOCK_MONOTONIC, fcitx::now(CLOCK_MONOTONIC) + kCommitSocketRetryUsec, 0,
                [this](fcitx::EventSourceTime *timer, uint64_t) {
                    if (setupCommitSocket()) {
                        timer->setEnabled(false);
                    } else {
                        timer->setNextInterval(kCommitSocketRetryUsec);
                        timer->setEnabled(true);
                    }
                    return true;
                });
        }
        registerEventWatchers();
    }

    ~EchoFlow() override {
        commitSocketTimer_.reset();
        ioEvent_.reset();
        clearVoicePreedit();
    }

private:
    bool setupCommitSocket() {
        const auto path = commitSocketPath();
        switch (commitSocket_.open(path)) {
        case echoflow::CommitSocket::Result::Busy:
            return false;
        case echoflow::CommitSocket::Result::Failed:
            FCITX_ERROR() << "deepin-echoflow failed to bind " << path
                          << ": " << strerror(commitSocket_.error());
            return true;
        case echoflow::CommitSocket::Result::Listening:
            break;
        }
        chmod(path.c_str(), S_IRUSR | S_IWUSR);
        ioEvent_ = instance_->eventLoop().addIOEvent(
            commitSocket_.fd(), fcitx::IOEventFlag::In,
            [this](fcitx::EventSourceIO *, int fd, fcitx::IOEventFlags flags) {
                return handleReadable(fd, flags);
            });
        FCITX_INFO() << "deepin-echoflow commit socket listening on " << path;
        return true;
    }

    void registerEventWatchers() {
        eventWatchers_.push_back(instance_->watchEvent(
            fcitx::EventType::InputContextFocusIn,
            fcitx::EventWatcherPhase::Default,
            [this](fcitx::Event &event) { handleFocusEvent(event, true); }));
        eventWatchers_.push_back(instance_->watchEvent(
            fcitx::EventType::InputContextFocusOut,
            fcitx::EventWatcherPhase::Default,
            [this](fcitx::Event &event) { handleFocusEvent(event, false); }));
        eventWatchers_.push_back(instance_->watchEvent(
            fcitx::EventType::InputContextCreated,
            fcitx::EventWatcherPhase::Default,
            [this](fcitx::Event &event) {
                handleInputContextLifetime(event, true);
            }));
        eventWatchers_.push_back(instance_->watchEvent(
            fcitx::EventType::InputContextDestroyed,
            fcitx::EventWatcherPhase::Default,
            [this](fcitx::Event &event) {
                handleInputContextLifetime(event, false);
            }));
        eventWatchers_.push_back(instance_->watchEvent(
            fcitx::EventType::InputContextCursorRectChanged,
            fcitx::EventWatcherPhase::Default,
            [this](fcitx::Event &event) { handleCursorRectChanged(event); }));
        eventWatchers_.push_back(instance_->watchEvent(
            fcitx::EventType::InputContextKeyEvent,
            fcitx::EventWatcherPhase::PreInputMethod,
            [this](fcitx::Event &event) { handleKeyEvent(event); }));
    }

    void handleFocusEvent(fcitx::Event &event, bool focused) {
        auto *icEvent = static_cast<fcitx::InputContextEvent *>(&event);
        fcitx::InputContext *ic = icEvent->inputContext();
        const bool enabled = featureEnabled();
        if (focused && ic) {
            // Keep lifetime/focus bookkeeping current while disabled so
            // re-enabling cannot leave a stale InputContext pointer behind.
            focusedInputContext_ = ic;
            if (!enabled) {
                disableVoiceInput();
                cancelPendingBlur();
                return;
            }
            if (keyboardGestureContext_ && keyboardGestureContext_ != ic) {
                resetKeyboardGesture();
            }
            if (voicePreeditInputContext_ && voicePreeditInputContext_ != ic) {
                cancelBoundVoiceSession();
            }
            if (blurPending_ && ic->program() != pendingBlurProgram_) {
                // Another program took the focus: a real switch, so the
                // deferred BLUR fires now instead of after the timeout.
                firePendingBlur();
            } else {
                cancelPendingBlur();
            }
            sendGeometryCommand(focusVerb(ic->program()), ic);
            return;
        }
        focusedInputContext_ = nullptr;
        if (!enabled) {
            disableVoiceInput();
            cancelPendingBlur();
            return;
        }
        // BLUR is deferred, not sent on the spot: Chromium-family apps blur
        // and refocus around clicks and internal focus moves, and the
        // transient half of such a pair must not discard a live recording or
        // an already-finished transcript.
        blurPending_ = true;
        pendingBlurProgram_ = ic ? ic->program() : std::string();
        blurTimer_->setNextInterval(
            static_cast<uint64_t>(kBlurDebounceMs) * 1000);
        blurTimer_->setEnabled(true);
    }

    // A FocusOut fired the timer or hit a different program: send the BLUR
    // now. BLUR discards the recording, so a later right Ctrl release must
    // not send a STOP for it.
    void firePendingBlur() {
        if (!blurPending_) {
            return;
        }
        cancelPendingBlur();
        resetKeyboardGesture();
        cancelBoundVoiceSession();
        echoflow::sendAddonBlur(runtimeDir());
    }

    void cancelPendingBlur() {
        blurPending_ = false;
        pendingBlurProgram_.clear();
        blurTimer_->setEnabled(false);
    }

    // The focus hint shows once per program run: the first focus reports
    // FOCUS (hint-eligible) and later ones REFOCUS (geometry only). A
    // program counts as restarted once its last input context is gone, so
    // quitting and reopening allows one more hint.
    const char *focusVerb(const std::string &program) {
        const int64_t now = fcitx::now(CLOCK_MONOTONIC);
        const auto inserted = hintedPrograms_.try_emplace(program, now);
        if (inserted.second) {
            return "FOCUS";
        }
        if (now - inserted.first->second <= kFocusChurnWindowMs * 1000 * 1000) {
            return "FOCUS";
        }
        return "REFOCUS";
    }

    void handleInputContextLifetime(fcitx::Event &event, bool created) {
        auto *icEvent = static_cast<fcitx::InputContextEvent *>(&event);
        fcitx::InputContext *ic = icEvent->inputContext();
        const std::string program = ic->program();
        if (!created && focusedInputContext_ == ic) {
            focusedInputContext_ = nullptr;
        }
        if (!created && keyboardGestureContext_ == ic) {
            resetKeyboardGesture();
        }
        if (!created && voicePreeditInputContext_ == ic) {
            resetHandsFreeSession();
            voicePreeditInputContext_ = nullptr;
            voicePreedit_.reset();
            const auto generation = activeVoiceGeneration_ != 0
                ? activeVoiceGeneration_ : clearedVoiceGeneration_;
            clearedVoiceGeneration_ = generation;
            activeVoiceGeneration_ = 0;
            if (generation != 0) sendControlCommand("CANCEL", true);
        }
        if (created) {
            ++liveInputContexts_[program];
            return;
        }
        const auto count = liveInputContexts_.find(program);
        if (count == liveInputContexts_.end() || --count->second > 0) {
            return;
        }
        liveInputContexts_.erase(count);
        hintedPrograms_.erase(program);
    }

    void handleCursorRectChanged(fcitx::Event &event) {
        if (!featureEnabled()) return;
        auto *icEvent = static_cast<fcitx::InputContextEvent *>(&event);
        if (focusedInputContext_ && icEvent->inputContext() == focusedInputContext_) {
            sendGeometryCommand("CARET", focusedInputContext_);
        }
    }

    // Caret geometry lets the UI anchor its hint and confirm long presses.
    // Password fields never expose it, so neither feature engages there.
    void sendGeometryCommand(const std::string &verb, fcitx::InputContext *ic) {
        const fcitx::Rect &rect = ic->cursorRect();
        if (rect.height() <= 0 ||
            ic->capabilityFlags().test(fcitx::CapabilityFlag::Password)) {
            sendFocusCommand(verb);
            return;
        }
        const std::string command =
            verb + " " + std::to_string(rect.left()) + " " +
            std::to_string(rect.top()) + " " +
            std::to_string(std::max(rect.width(), 0)) + " " +
            std::to_string(rect.height());
        sendFocusCommand(command);
    }

    void updateShortcutReleaseTimer() {
        const auto next = shortcutReleases_.nextDeadline();
        if (!next) {
            shortcutReleaseTimer_->setEnabled(false);
            return;
        }
        shortcutReleaseTimer_->setTime(*next);
        shortcutReleaseTimer_->setEnabled(true);
    }

    void resetKeyboardGesture() {
        chordTimer_->setEnabled(false);
        shortcutReleaseTimer_->setEnabled(false);
        for (const auto &release : shortcutReleases_.clear()) {
            consumedShortcutKeys_.erase(release.key);
            shortcutHoldRequests_.erase(release.key);
        }
        deferredShortcut_ = VoiceShortcut::None;
        pressedShortcuts_ = 0;
        holdRequest_ = 0;
        holdActive_ = false;
        boundHoldRequest_ = 0;
        mouseHoldPending_ = false;
        shortcutTriggered_ = false;
        handsFreeTap_ = false;
        pendingKeyboardRequest_ = 0;
        pendingKeyboardContext_ = nullptr;
        keyboardGestureContext_ = nullptr;
    }

    void startShortcut(VoiceShortcut shortcut) {
        if (!featureEnabled() || shortcut == VoiceShortcut::None) return;
        const bool handsFree = shortcut == shortcuts_.handsFree;
        if (shortcut != shortcuts_.hold && !handsFree) return;
        auto *ic = focusedInputContext_;
        if (!ic || !ic->hasFocus() || !echoflow::isVoiceInputAllowed(ic->capabilityFlags())) {
            sendFocusCommand("INPUT_FIELD_REQUIRED");
            return;
        }
        lastKeyboardRequest_ = std::max(lastKeyboardRequest_ + 1, fcitx::now(CLOCK_MONOTONIC));
        const auto request = lastKeyboardRequest_;
        const char *command = handsFree ? "START_HANDS_FREE " : "START_KEY_HOLD ";
        if (!sendControlCommand(command + std::to_string(request), true)) return;
        pendingKeyboardRequest_ = request;
        pendingKeyboardContext_ = ic;
        pendingHandsFree_ = handsFree;
        shortcutTriggered_ = true;
        if (!handsFree) holdRequest_ = request;
    }

    void handleShortcutModifier(VoiceShortcut shortcut, fcitx::KeyEvent &event) {
        const auto bit = static_cast<unsigned>(shortcut);
        if (event.isRelease()) {
            if (consumedModifierMask_ & bit) {
                consumedModifierMask_ &= ~bit;
                event.filterAndAccept();
            }
            if ((pressedShortcuts_ & bit) == 0) return;
            if (deferredShortcut_ == shortcut) {
                chordTimer_->setEnabled(false);
                deferredShortcut_ = VoiceShortcut::None;
                startShortcut(shortcut);
            }
            pressedShortcuts_ &= ~bit;
            if (holdRequest_ && (echoflow::shortcutModifiers(shortcuts_.hold) & bit)) {
                sendControlCommand("STOP_KEY " + std::to_string(holdRequest_), true);
                holdRequest_ = 0;
                boundHoldRequest_ = 0;
                mouseHoldPending_ = false;
                if (holdActive_) {
                    handsFreeFinalizing_ = true;
                    holdActive_ = false;
                }
            }
            if (!pressedShortcuts_) {
                if (std::exchange(handsFreeTap_, false)) startShortcut(shortcuts_.handsFree);
                shortcutTriggered_ = false;
            }
            return;
        }
        if (event.rawKey().states().test(fcitx::KeyState::Repeat) || (pressedShortcuts_ & bit)) {
            if (consumedModifierMask_ & bit) event.filterAndAccept();
            return;
        }
        if (!pressedShortcuts_) {
            if (event.inputContext() != focusedInputContext_) return;
            keyboardGestureContext_ = event.inputContext();
            shortcuts_ = echoflow::readSessionVoiceShortcuts(runtimeDir());
            if (!shortcuts_.globalWakeup) {
                keyboardGestureContext_ = nullptr;
                return;
            }
        } else if (event.inputContext() != keyboardGestureContext_) {
            return;
        }
        const bool suppressModifier = shortcut == VoiceShortcut::RightAlt || shortcut == VoiceShortcut::LeftAlt
            || shortcut == VoiceShortcut::LeftSuper || shortcut == VoiceShortcut::RightSuper;
        if (suppressModifier && echoflow::usesModifier(shortcuts_, shortcut)
            && event.inputContext() == focusedInputContext_ && focusedInputContext_
            && focusedInputContext_->hasFocus()
            && echoflow::isVoiceInputAllowed(focusedInputContext_->capabilityFlags())) {
            consumedModifierMask_ |= bit;
            event.filterAndAccept();
        }
        pressedShortcuts_ |= bit;
        if (shortcutTriggered_) return;
        const auto pressed = static_cast<VoiceShortcut>(pressedShortcuts_);
        const auto holdMask = static_cast<unsigned>(shortcuts_.hold);
        const auto handsFreeMask = static_cast<unsigned>(shortcuts_.handsFree);
        const auto isChord = [](unsigned mask) { return mask && (mask & (mask - 1)); };
        const bool chordEnabled = isChord(holdMask) || isChord(handsFreeMask);
        const auto modifiers = event.rawKey().states() & fcitx::KeyState::SimpleMask;
        fcitx::KeyStates allowed;
        if (pressedShortcuts_ & (static_cast<unsigned>(VoiceShortcut::RightCtrl)
                                 | static_cast<unsigned>(VoiceShortcut::LeftCtrl))) {
            allowed |= fcitx::KeyState::Ctrl;
        }
        if (pressedShortcuts_ & (static_cast<unsigned>(VoiceShortcut::RightAlt)
                                 | static_cast<unsigned>(VoiceShortcut::LeftAlt))) {
            allowed |= fcitx::KeyState::Alt;
        }
        if (pressedShortcuts_ & (static_cast<unsigned>(VoiceShortcut::LeftShift)
                                 | static_cast<unsigned>(VoiceShortcut::RightShift))) {
            allowed |= fcitx::KeyState::Shift;
        }
        if (pressedShortcuts_ & (static_cast<unsigned>(VoiceShortcut::LeftSuper)
                                 | static_cast<unsigned>(VoiceShortcut::RightSuper))) {
            allowed |= fcitx::KeyState::Super;
            allowed |= fcitx::KeyState::Super2;
            allowed |= fcitx::KeyState::Meta;
        }
        handsFreeTap_ = pressed == shortcuts_.handsFree && !(modifiers & ~allowed);
        if (isChord(pressedShortcuts_) && chordEnabled) {
            chordTimer_->setEnabled(false);
            deferredShortcut_ = VoiceShortcut::None;
            if (pressed == shortcuts_.hold) startShortcut(pressed);
        } else if (pressed == shortcuts_.hold) {
            // Let the second modifier complete the chord before triggering the single key.
            if (chordEnabled) {
                deferredShortcut_ = pressed;
                chordTimer_->setNextInterval(kChordWaitUsec);
                chordTimer_->setEnabled(true);
            } else {
                startShortcut(pressed);
            }
        }
    }

    bool featureEnabled() {
        const int64_t now = fcitx::now(CLOCK_MONOTONIC);
        if (lastFeatureStateCheck_ == 0 || now - lastFeatureStateCheck_ >= 250000) {
            featureEnabled_ = echoflow::isFeatureEnabled();
            lastFeatureStateCheck_ = now;
        }
        return featureEnabled_;
    }

    void disableVoiceInput() {
        if (holdRequest_ != 0) {
            sendControlCommand("STOP_KEY " + std::to_string(holdRequest_), true);
        }
        if (handsFreeRequest_ != 0) {
            sendControlCommand("STOP_KEY " + std::to_string(handsFreeRequest_), true);
        }
        if (hasBoundVoiceSession()) cancelBoundVoiceSession();
        resetKeyboardGesture();
        resetHandsFreeSession();
        consumedModifierMask_ = 0;
        consumedShortcutKeys_.clear();
        consumedEndKeys_.clear();
        shortcutHoldRequests_.clear();
    }

    void handleKeyEvent(fcitx::Event &event) {
        if (!featureEnabled()) {
            disableVoiceInput();
            return;
        }
        auto &keyEvent = static_cast<fcitx::KeyEvent &>(event);
        const auto key = keyEvent.origKey();
        const bool repeat = keyEvent.rawKey().states().test(fcitx::KeyState::Repeat);
        const auto modifier = echoflow::shortcutModifierFromKeySym(key.sym());
        const int captureKey = key.code() ? key.code() : static_cast<int>(key.sym());
        echoflow::ShortcutCaptureRequest captureRequest;
        if (readShortcutCaptureRequest(&captureRequest)) {
            if (captureToken_ != captureRequest.token) {
                captureToken_ = captureRequest.token;
                captureState_.reset();
            }
            const unsigned bit = static_cast<unsigned>(modifier);
            if (bit) {
                if (!keyEvent.isRelease()) {
                    captureState_.press(modifier);
                    capturedShortcutKeys_.insert(captureKey);
                } else {
                    capturedShortcutKeys_.erase(captureKey);
                    const auto shortcut = captureState_.release(modifier);
                    if (shortcut) {
                        echoflow::ShortcutCaptureRequest taken;
                        if (readShortcutCaptureRequest(&taken, true, captureToken_))
                            sendFocusCommand("SHORTCUT_CAPTURE " + taken.target + " " + taken.token + " "
                                + echoflow::voiceShortcutId(*shortcut));
                        captureToken_.clear();
                    }
                }
                keyEvent.filterAndAccept();
                return;
            }
            const auto shortcut = captureState_.key(key.sym());
            const bool editKey = echoflow::isShortcutCaptureEditKey(key.sym(), captureState_.hasModifiers());
            if (!keyEvent.isRelease() && !repeat && (shortcut || !editKey)) {
                echoflow::ShortcutCaptureRequest taken;
                if (readShortcutCaptureRequest(&taken, true, captureToken_)) {
                    capturedShortcutKeys_.insert(captureKey);
                    sendFocusCommand("SHORTCUT_CAPTURE " + taken.target + " " + taken.token + " "
                        + (shortcut ? echoflow::voiceShortcutId(*shortcut) : "invalid"));
                }
                captureToken_.clear();
                captureState_.reset();
                keyEvent.filterAndAccept();
                return;
            }
        } else {
            captureToken_.clear();
            captureState_.reset();
        }
        if (capturedShortcutKeys_.count(captureKey)) {
            if (keyEvent.isRelease()) capturedShortcutKeys_.erase(captureKey);
            keyEvent.filterAndAccept();
            return;
        }
        if (consumedShortcutKeys_.count(captureKey)) {
            if (keyEvent.isRelease()) {
                const auto request = shortcutHoldRequests_.find(captureKey);
                shortcutReleases_.release(captureKey,
                    request == shortcutHoldRequests_.end() ? 0 : request->second,
                    fcitx::now(CLOCK_MONOTONIC));
                updateShortcutReleaseTimer();
            } else if (shortcutReleases_.press(captureKey)) {
                updateShortcutReleaseTimer();
            }
            keyEvent.filterAndAccept();
            return;
        }
        if (mouseHoldRecording_ || (holdActive_
            && !(keyEvent.isRelease()
                 && (echoflow::shortcutModifiers(shortcuts_.hold)
                     & static_cast<unsigned>(modifier))))) {
            keyEvent.filterAndAccept();
            return;
        }
        if (!keyEvent.isRelease() && !repeat && !handsFreeRequest_ && !handsFreeStopPending_) {
            const auto candidate = echoflow::shortcutFromKeySym(pressedShortcuts_, key.sym());
            const bool standaloneFunction = !pressedShortcuts_ && candidate
                && echoflow::isFunctionShortcutKey(echoflow::shortcutKey(*candidate))
                && !(keyEvent.rawKey().states() & fcitx::KeyState::SimpleMask);
            if (standaloneFunction && keyEvent.inputContext() == focusedInputContext_) {
                shortcuts_ = echoflow::readSessionVoiceShortcuts(runtimeDir());
                if (shortcuts_.globalWakeup) keyboardGestureContext_ = keyEvent.inputContext();
            }
            if ((pressedShortcuts_ || standaloneFunction) && candidate
                && shortcuts_.globalWakeup && keyEvent.inputContext() == keyboardGestureContext_) {
                const auto pressed = *candidate;
                if (pressed == shortcuts_.hold || pressed == shortcuts_.handsFree) {
                    chordTimer_->setEnabled(false);
                    deferredShortcut_ = VoiceShortcut::None;
                    handsFreeTap_ = false;
                    consumedShortcutKeys_.insert(captureKey);
                    const auto previousRequest = holdRequest_;
                    startShortcut(pressed);
                    if (holdRequest_ && holdRequest_ != previousRequest)
                        shortcutHoldRequests_[captureKey] = holdRequest_;
                    keyEvent.filterAndAccept();
                    return;
                }
            }
        }
        const auto keyId = key.code() ? key.code() : static_cast<int>(key.sym());
        if (consumedEndKeys_.count(keyId)) {
            if (keyEvent.isRelease()) consumedEndKeys_.erase(keyId);
            if (keyEvent.isRelease() || repeat) {
                keyEvent.filterAndAccept();
                return;
            }
            consumedEndKeys_.erase(keyId);
        }

        if (!keyEvent.isRelease() && handsFreeRequest_ && !handsFreeStopPending_
            && keyEvent.inputContext() == voicePreeditInputContext_) {
            if (repeat) return;
            if (!echoflow::isVoiceInputAllowed(voicePreeditInputContext_->capabilityFlags())) {
                cancelBoundVoiceSession();
                return;
            }
            if (sendControlCommand("STOP_KEY " + std::to_string(handsFreeRequest_))) {
                handsFreeStopPending_ = true;
                consumedEndKeys_.insert(keyId);
                keyEvent.filterAndAccept();
            }
            return;
        }

        if (modifier != VoiceShortcut::None) {
            handleShortcutModifier(modifier, keyEvent);
            return;
        }
        if (!keyEvent.isRelease()) handsFreeTap_ = false;
        if (!keyEvent.isRelease() && !key.isModifier()) {
            if (deferredShortcut_ != VoiceShortcut::None) {
                chordTimer_->setEnabled(false);
                deferredShortcut_ = VoiceShortcut::None;
            }
            pendingKeyboardRequest_ = 0;
            pendingKeyboardContext_ = nullptr;
            sendFocusCommand("TYPED");
            if (keyEvent.inputContext() == voicePreeditInputContext_
                && (handsFreeStopPending_ || handsFreeFinalizing_)) {
                // Let the input method own its preedit while the voice result is pending.
                restoreVoicePreedit();
                suppressVoicePreview_ = true;
            } else if (hasBoundVoiceSession()) {
                cancelBoundVoiceSession();
            }
        }
    }

    bool handleReadable(int fd, fcitx::IOEventFlags flags) {
        if (flags.testAny(fcitx::IOEventFlag::Err) ||
            flags.testAny(fcitx::IOEventFlag::Hup)) {
            FCITX_WARN() << "deepin-echoflow socket event error/hangup";
        }

        while (true) {
            sockaddr_un peer {};
            socklen_t peerLen = sizeof(peer);
            std::array<char, kMaxMessageSize> buffer {};
            ssize_t len =
                recvfrom(fd, buffer.data(), buffer.size(), 0,
                         reinterpret_cast<sockaddr *>(&peer), &peerLen);
            if (len < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    return true;
                }
                FCITX_WARN() << "deepin-echoflow recvfrom failed: "
                             << strerror(errno);
                return true;
            }
            handleMessage(std::string(buffer.data(), static_cast<size_t>(len)),
                          peer, peerLen);
        }
    }

    void handleMessage(const std::string &text, const sockaddr_un &peer,
                       socklen_t peerLen) {
        Request request = parseRequest(text);
        if (!featureEnabled() && request.type != Request::Type::Ping) {
            disableVoiceInput();
            reply(peer, peerLen, "ERR disabled");
            return;
        }
        if (request.type == Request::Type::Ping) {
            reply(peer, peerLen, "PONG");
            return;
        }
        if (request.type == Request::Type::BeginVoice) {
            if (!voiceGenerations_.canBegin(request.generation)) {
                reply(peer, peerLen, "ERR stale-generation");
                return;
            }
            auto *ic = focusedInputContext_;
            if (!ic || !ic->hasFocus() ||
                !echoflow::isVoiceInputAllowed(ic->capabilityFlags())) {
                reply(peer, peerLen, "ERR no-eligible-input-context");
                return;
            }
            if (request.keyboardRequest && (request.keyboardRequest != pendingKeyboardRequest_
                                            || ic != pendingKeyboardContext_)) {
                reply(peer, peerLen, "ERR stale-keyboard-request");
                return;
            }
            // One service owns the control socket. A newer BEGIN can replace
            // a binding left behind when that service died without cancelling.
            clearVoicePreedit();
            mouseHoldPending_ = request.mouseHold;
            boundHoldRequest_ = request.keyboardRequest;
            startingHandsFreeRequest_ = request.keyboardRequest && pendingHandsFree_
                ? request.keyboardRequest : 0;
            pendingKeyboardRequest_ = 0;
            pendingKeyboardContext_ = nullptr;
            voiceGenerations_.begin(request.generation);
            activeVoiceGeneration_ = request.generation;
            clearedVoiceGeneration_ = 0;
            lastPreeditRevision_ = 0;
            voiceCommitAllowed_ = false;
            voicePreeditInputContext_ = ic;
            voicePreedit_.begin(ic->inputPanel());
            reply(peer, peerLen, "OK");
            return;
        }
        if (request.type == Request::Type::Recording) {
            const bool keyboardHold = holdRequest_ != 0 && holdRequest_ == boundHoldRequest_;
            if ((!startingHandsFreeRequest_ && !handsFreeStopPending_ && !keyboardHold
                 && !mouseHoldPending_)
                || request.generation != activeVoiceGeneration_
                || !voicePreeditInputContext_ || voicePreeditInputContext_ != focusedInputContext_
                || !voicePreeditInputContext_->hasFocus()) {
                reply(peer, peerLen, "ERR stale-hands-free-recording");
                return;
            }
            if (startingHandsFreeRequest_) {
                handsFreeRequest_ = std::exchange(startingHandsFreeRequest_, 0);
            }
            if (keyboardHold) {
                holdActive_ = true;
            }
            if (mouseHoldPending_) {
                mouseHoldRecording_ = true;
                mouseHoldPending_ = false;
            }
            handsFreeStopPending_ = false;
            reply(peer, peerLen, "OK");
            return;
        }
        if (request.type == Request::Type::Finishing) {
            if (request.generation == activeVoiceGeneration_) {
                handsFreeRequest_ = 0;
                startingHandsFreeRequest_ = 0;
                handsFreeStopPending_ = false;
                handsFreeFinalizing_ = true;
                boundHoldRequest_ = 0;
                mouseHoldPending_ = false;
            }
            reply(peer, peerLen, "OK");
            return;
        }
        if (request.type == Request::Type::HoldEnd) {
            if (request.generation == activeVoiceGeneration_) {
                mouseHoldRecording_ = false;
                mouseHoldPending_ = false;
                boundHoldRequest_ = 0;
                handsFreeFinalizing_ = true;
            }
            reply(peer, peerLen, "OK");
            return;
        }
        if (request.type == Request::Type::CancelVoice) {
            const bool activeMatch = request.generation == activeVoiceGeneration_;
            const bool justFinalizedMatch = request.generation == clearedVoiceGeneration_;
            if (!activeMatch && !justFinalizedMatch) {
                reply(peer, peerLen, "ERR stale-generation");
                return;
            }
            clearVoicePreedit();
            mouseHoldRecording_ = false;
            mouseHoldPending_ = false;
            boundHoldRequest_ = 0;
            activeVoiceGeneration_ = 0;
            clearedVoiceGeneration_ = request.generation;
            voiceCommitAllowed_ = false;
            voicePreeditInputContext_ = nullptr;
            reply(peer, peerLen, "OK");
            return;
        }
        if (request.type != Request::Type::ClearPreedit
            && request.type != Request::Type::Preedit && request.text.empty()) {
            reply(peer, peerLen, "ERR empty-text");
            return;
        }
        if (request.text.find('\0') != std::string::npos ||
            !fcitx::utf8::validate(request.text)) {
            reply(peer, peerLen, "ERR invalid-text");
            return;
        }

        if (request.type == Request::Type::ClearPreedit) {
            if (request.generation != activeVoiceGeneration_) {
                reply(peer, peerLen, "ERR stale-generation");
                return;
            }
            clearVoicePreedit(false);
            activeVoiceGeneration_ = 0;
            clearedVoiceGeneration_ = request.generation;
            voiceCommitAllowed_ = true;
            reply(peer, peerLen, "OK");
            return;
        }

        if (request.type == Request::Type::Preedit) {
            fcitx::InputContext *ic = voicePreeditInputContext_;
            if (request.generation == 0 || request.generation != activeVoiceGeneration_
                || request.generation <= clearedVoiceGeneration_ || request.revision == 0
                || request.revision <= lastPreeditRevision_ || !ic) {
                reply(peer, peerLen, "ERR stale-generation");
                return;
            }
            if (ic != focusedInputContext_ || !ic->hasFocus() ||
                !echoflow::isVoiceInputAllowed(ic->capabilityFlags())) {
                reply(peer, peerLen, "ERR input-context-changed");
                return;
            }
            lastPreeditRevision_ = request.revision;
            if (suppressVoicePreview_) {
                reply(peer, peerLen, "OK");
                return;
            }
            const bool inlinePreedit = ic->isPreeditEnabled()
                && ic->capabilityFlags().test(fcitx::CapabilityFlag::Preedit);
            voicePreedit_.update(ic->inputPanel(), request.text, inlinePreedit);
            ic->updatePreedit();
            ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
            reply(peer, peerLen, "OK");
            return;
        }

        fcitx::InputContext *ic = voicePreeditInputContext_;
        if (request.generation != 0) {
            const bool activeMatch = request.generation == activeVoiceGeneration_;
            // Accept legacy CLEAR_PREEDIT -> COMMIT clients too. New clients
            // commit directly so composition and final text change in one event.
            const bool clearedMatch = activeVoiceGeneration_ == 0 && voiceCommitAllowed_
                && request.generation == clearedVoiceGeneration_;
            if ((!activeMatch && !clearedMatch) || !ic || !ic->hasFocus()
                || ic != focusedInputContext_
                || !echoflow::isVoiceInputAllowed(ic->capabilityFlags())) {
                reply(peer, peerLen, "ERR stale-generation");
                return;
            }
        } else if (!ic) {
            ic = focusedInputContext_ ? focusedInputContext_
                                      : instance_->lastFocusedInputContext();
        }
        if (!ic) {
            reply(peer, peerLen, "ERR no-focused-input-context");
            return;
        }

        clearVoicePreedit();
        if (request.generation != 0) {
            activeVoiceGeneration_ = 0;
            clearedVoiceGeneration_ = request.generation;
            voiceCommitAllowed_ = false;
        }
        voicePreeditInputContext_ = nullptr;
        if (ic->capabilityFlags() &
            fcitx::CapabilityFlag::CommitStringWithCursor) {
            ic->commitStringWithCursor(request.text,
                                       fcitx::utf8::length(request.text));
        } else {
            ic->commitString(request.text);
        }
        reply(peer, peerLen, "OK");
    }

    bool hasBoundVoiceSession() const {
        return activeVoiceGeneration_ != 0
            || (voicePreeditInputContext_ && clearedVoiceGeneration_ != 0);
    }

    void cancelBoundVoiceSession() {
        const auto generation = activeVoiceGeneration_ != 0
            ? activeVoiceGeneration_ : clearedVoiceGeneration_;
        clearVoicePreedit();
        activeVoiceGeneration_ = 0;
        clearedVoiceGeneration_ = generation;
        voiceCommitAllowed_ = false;
        voicePreeditInputContext_ = nullptr;
        if (generation != 0) {
            sendControlCommand("CANCEL", true);
        }
    }

    void resetHandsFreeSession() {
        handsFreeRequest_ = 0;
        startingHandsFreeRequest_ = 0;
        handsFreeStopPending_ = false;
        handsFreeFinalizing_ = false;
        mouseHoldRecording_ = false;
        holdActive_ = false;
        boundHoldRequest_ = 0;
        mouseHoldPending_ = false;
        suppressVoicePreview_ = false;
    }

    void restoreVoicePreedit() {
        auto *ic = voicePreeditInputContext_;
        if (ic && voicePreedit_.restore(ic->inputPanel())) {
            ic->updatePreedit();
            ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
        }
    }

    void clearVoicePreedit(bool releaseTarget = true) {
        resetHandsFreeSession();
        restoreVoicePreedit();
        if (releaseTarget) voicePreeditInputContext_ = nullptr;
    }

    void reply(const sockaddr_un &peer, socklen_t peerLen,
               const char *message) {
        if (peerLen == 0 || peer.sun_path[0] == '\0') {
            return;
        }
        if (sendto(commitSocket_.fd(), message, strlen(message), 0,
                   reinterpret_cast<const sockaddr *>(&peer), peerLen) < 0) {
            FCITX_WARN() << "deepin-echoflow reply failed: " << strerror(errno);
        }
    }

    fcitx::Instance *instance_ = nullptr;
    int64_t lastFeatureStateCheck_ = 0;
    bool featureEnabled_ = true;
    echoflow::CommitSocket commitSocket_;
    echoflow::VoiceShortcuts shortcuts_;
    VoiceShortcut deferredShortcut_ = VoiceShortcut::None;
    unsigned pressedShortcuts_ = 0;
    bool shortcutTriggered_ = false;
    bool handsFreeTap_ = false;
    unsigned consumedModifierMask_ = 0;
    std::string captureToken_;
    echoflow::ShortcutCaptureState captureState_;
    std::set<int> capturedShortcutKeys_;
    std::set<int> consumedShortcutKeys_;
    std::map<int, std::uint64_t> shortcutHoldRequests_;
    echoflow::ShortcutReleaseDebouncer shortcutReleases_;
    bool handsFreeStopPending_ = false;
    bool handsFreeFinalizing_ = false;
    bool mouseHoldRecording_ = false;
    bool suppressVoicePreview_ = false;
    bool pendingHandsFree_ = false;
    std::uint64_t lastKeyboardRequest_ = 0;
    std::uint64_t pendingKeyboardRequest_ = 0;
    std::uint64_t holdRequest_ = 0;
    bool holdActive_ = false;
    std::uint64_t boundHoldRequest_ = 0;
    bool mouseHoldPending_ = false;
    std::uint64_t startingHandsFreeRequest_ = 0;
    std::uint64_t handsFreeRequest_ = 0;
    fcitx::InputContext *pendingKeyboardContext_ = nullptr;
    fcitx::InputContext *keyboardGestureContext_ = nullptr;
    std::set<int> consumedEndKeys_;
    std::unique_ptr<fcitx::EventSourceTime> chordTimer_;
    std::unique_ptr<fcitx::EventSourceTime> shortcutReleaseTimer_;
    // program name -> monotonic timestamp of its first FOCUS in this run.
    std::map<std::string, int64_t> hintedPrograms_;
    std::map<std::string, int> liveInputContexts_;
    std::unique_ptr<fcitx::EventSourceIO> ioEvent_;
    std::unique_ptr<fcitx::EventSourceTime> commitSocketTimer_;
    std::unique_ptr<fcitx::EventSourceTime> blurTimer_;
    // Whether a FocusOut's BLUR is still within the debounce window, and the
    // program that lost focus (empty when the event carried no input context).
    bool blurPending_ = false;
    std::string pendingBlurProgram_;
    std::vector<std::unique_ptr<fcitx::HandlerTableEntry<fcitx::EventHandler>>>
        eventWatchers_;
    fcitx::InputContext *focusedInputContext_ = nullptr;
    fcitx::InputContext *voicePreeditInputContext_ = nullptr;
    echoflow::VoiceGenerations voiceGenerations_;
    std::uint64_t activeVoiceGeneration_ = 0;
    std::uint64_t clearedVoiceGeneration_ = 0;
    bool voiceCommitAllowed_ = false;
    std::uint64_t lastPreeditRevision_ = 0;
    echoflow::VoicePreedit voicePreedit_;
};

class EchoFlowFactory final : public fcitx::AddonFactory {
public:
    fcitx::AddonInstance *create(fcitx::AddonManager *manager) override {
        return new EchoFlow(manager);
    }
};

} // namespace

FCITX_ADDON_FACTORY(EchoFlowFactory)
