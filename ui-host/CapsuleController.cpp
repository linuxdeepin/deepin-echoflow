// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "CapsuleController.h"

#include "ScreenGeometry.h"
#include "Logging.h"

#include <utility>

#include <QDebug>
#include <QGuiApplication>
#include <QRect>
#include <QScreen>
#include <QStringList>

using echoflow::hasCaret;

QString CapsuleController::phaseName(Phase phase) {
    switch (phase) {
    case CapsuleController::Phase::Idle:
        return QStringLiteral("idle");
    case CapsuleController::Phase::Recording:
        return QStringLiteral("recording");
    case CapsuleController::Phase::Transcribing:
        return QStringLiteral("transcribing");
    case CapsuleController::Phase::Cancelling:
        return QStringLiteral("cancelling");
    case CapsuleController::Phase::Polishing:
        return QStringLiteral("polishing");
    case CapsuleController::Phase::MicrophoneBusy:
        return QStringLiteral("microphone_busy");
    case CapsuleController::Phase::InputFieldRequired:
        return QStringLiteral("input_field_required");
    case CapsuleController::Phase::NoSpeech:
        return QStringLiteral("no_speech");
    case CapsuleController::Phase::RecordingTimeout:
        return QStringLiteral("recording_timeout");
    case CapsuleController::Phase::PolishTimeout:
        return QStringLiteral("polish_timeout");
    }
    return {};
}

CapsuleController::CapsuleController(SendCommand sendCommand, QObject *parent)
    : QObject(parent)
    , sendCommand_(std::move(sendCommand)) {
    noticeTimer_.setSingleShot(true);
    noticeTimer_.setInterval(kNoticeTimeoutMs);
    connect(&noticeTimer_, &QTimer::timeout, this, [this] {
        if (queuedTimeoutNotice_ == QStringLiteral("POLISH_TIMEOUT")) {
            queuedTimeoutNotice_.clear();
            phase_ = Phase::PolishTimeout;
            message_ = tr("Polishing timed out");
            noticeTimer_.start();
        } else if (queuedTimeoutNotice_ == QStringLiteral("RECORDING_TIMEOUT")) {
            queuedTimeoutNotice_.clear();
            phase_ = Phase::RecordingTimeout;
            message_ = tr("Recording timed out");
            noticeTimer_.start();
        } else {
            phase_ = Phase::Idle;
            message_.clear();
        }
        updateHint();
        publish();
    });
    recordingClockTimer_.setInterval(100);
    recordingClockTimer_.setTimerType(Qt::PreciseTimer);
    connect(&recordingClockTimer_, &QTimer::timeout,
            this, &CapsuleController::recordingDurationChanged);
    audioLevelTimer_.setSingleShot(true);
    audioLevelTimer_.setInterval(kAudioLevelTimeoutMs);
    connect(&audioLevelTimer_, &QTimer::timeout, this, [this] { setAudioLevel(0); });
    placementTimer_.setSingleShot(true);
    connect(&placementTimer_, &QTimer::timeout, this, &CapsuleController::publish);
    const auto watchScreen = [this](QScreen *screen) {
        connect(screen, &QScreen::geometryChanged, this, &CapsuleController::schedulePlacementUpdate);
        connect(screen, &QScreen::availableGeometryChanged,
                this, &CapsuleController::schedulePlacementUpdate);
    };
    auto *app = qGuiApp;
    for (auto *screen : app->screens()) {
        watchScreen(screen);
    }
    connect(app, &QGuiApplication::screenAdded, this, [this, watchScreen](QScreen *screen) {
        watchScreen(screen);
        schedulePlacementUpdate();
    });
    connect(app, &QGuiApplication::screenRemoved, this, &CapsuleController::schedulePlacementUpdate);
    connect(app, &QGuiApplication::primaryScreenChanged,
            this, &CapsuleController::schedulePlacementUpdate);
    clock_.start();
    hintTimer_.setSingleShot(true);
    hintTimer_.setInterval(kDefaultHintTimeoutMs);
    // Chromium blurs and refocuses its input context several times per
    // click; coalescing keeps the hint from flickering through that churn.
    hintPublishTimer_.setSingleShot(true);
    hintPublishTimer_.setInterval(kHintSettleMs);
    connect(&hintPublishTimer_, &QTimer::timeout, this, &CapsuleController::publishHint);
    connect(&hintTimer_, &QTimer::timeout, this, [this] {
        hintRequested_ = false;
        updateHint();
    });
}

bool CapsuleController::persistent() const {
    return persistent_;
}

bool CapsuleController::idle() const {
    return phase_ == Phase::Idle;
}

void CapsuleController::setHintTimeout(int milliseconds) {
    hintTimer_.setInterval(milliseconds);
}

void CapsuleController::setVoiceUiEnabled(bool enabled) {
    if (voiceUiEnabled_ == enabled) return;
    voiceUiEnabled_ = enabled;
    if (!voiceUiEnabled_) {
        hintRequested_ = false;
        hintTimer_.stop();
    }
    updateHint();
    publish();
}

void CapsuleController::setPersistent(bool persistent) {
    if (persistent_ == persistent) {
        return;
    }

    persistent_ = persistent;
    emit persistentChanged(persistent_);
    updateHint();

    if (persistent_) {
        publish();
        sendCommand_("STATUS");
        return;
    }

    phase_ = Phase::Cancelling;
    stopRecordingClock();
    resetAudioLevel();
    message_ = tr("Cancelling");
    publish();
    sendCommand_("CANCEL");
}

void CapsuleController::setFocusHintEnabled(bool enabled) {
    focusHintEnabled_ = enabled;
    updateHint();
}

void CapsuleController::setLongPressHint(bool longPressAvailable) {
    longPressHint_ = longPressAvailable;
    updateHint();
}

bool CapsuleController::applyServiceMessage(QString message) {
    const qsizetype separator = message.indexOf(QLatin1Char(' '));
    const QString verb = separator < 0 ? message : message.first(separator);
    if (verb == QStringLiteral("FOCUS") || verb == QStringLiteral("REFOCUS")
        || verb == QStringLiteral("CARET") || verb == QStringLiteral("TYPED")
        || verb == QStringLiteral("BLUR")) {
        return applyFocusMessage(verb, separator < 0 ? QString() : message.sliced(separator + 1));
    }

    if (verb == QStringLiteral("AUDIO_LEVEL")) {
        if (phase_ != Phase::Recording || separator < 0) return false;
        const auto values = message.sliced(separator + 1).split(QLatin1Char(' '), Qt::SkipEmptyParts);
        // Accept legacy scalar/five-/seven-band senders and the current
        // ten-band frame. Validate the whole snapshot atomically.
        if (values.size() != 1 && values.size() != 6 && values.size() != 8
            && values.size() != 11) return false;
        QList<double> levels;
        for (const auto& value : values) {
            bool ok = false;
            const auto level = value.toUInt(&ok);
            if (!ok || level > 1000) return false;
            levels.append(level / 1000.0);
        }
        QVariantList waveform;
        if (levels.size() > 1) {
            for (qsizetype i = 1; i < levels.size(); ++i) waveform.append(levels[i]);
        }
        setAudioLevel(levels.front(), waveform);
        audioLevelTimer_.start();
        return true;
    }

    const auto isTimeoutNotice = [](const QString &verb) {
        return verb == QStringLiteral("POLISH_TIMEOUT")
            || verb == QStringLiteral("RECORDING_TIMEOUT");
    };
    const bool currentTimeoutNotice = phase_ == Phase::PolishTimeout
        || phase_ == Phase::RecordingTimeout;
    if (currentTimeoutNotice && noticeTimer_.isActive() && isTimeoutNotice(message)
        && message != (phase_ == Phase::PolishTimeout ? QStringLiteral("POLISH_TIMEOUT")
                                                      : QStringLiteral("RECORDING_TIMEOUT"))) {
        queuedTimeoutNotice_ = message;
        return true;
    }

    const auto previousPhase = phase_;
    bool processingFinished = false;
    if (message == QStringLiteral("RECORDING")) {
        queuedTimeoutNotice_.clear();
        recognitionProcessingActive_ = false;
        noticeTimer_.stop();
        phase_ = Phase::Recording;
        message_ = tr("Listening");
    } else if (message == QStringLiteral("TRANSCRIBING")) {
        recognitionProcessingActive_ = true;
        phase_ = Phase::Transcribing;
        message_ = tr("Recognition in progress...");
    } else if (message == QStringLiteral("POLISHING")) {
        recognitionProcessingActive_ = true;
        phase_ = Phase::Polishing;
        message_ = tr("Recognizing and polishing...");
    } else if (message == QStringLiteral("MICROPHONE_BUSY")) {
        phase_ = Phase::MicrophoneBusy;
        message_ = tr("Microphone is in use");
    } else if (message == QStringLiteral("INPUT_FIELD_REQUIRED")) {
        phase_ = Phase::InputFieldRequired;
        message_ = tr("Activate an input field");
    } else if (message == QStringLiteral("NO_SPEECH")) {
        recognitionProcessingActive_ = false;
        phase_ = Phase::NoSpeech;
        message_ = tr("No speech detected");
    } else if (message == QStringLiteral("RECORDING_TIMEOUT")) {
        recognitionProcessingActive_ = false;
        phase_ = Phase::RecordingTimeout;
        message_ = tr("Recording timed out");
    } else if (message == QStringLiteral("POLISH_TIMEOUT")) {
        phase_ = Phase::PolishTimeout;
        message_ = tr("Polishing timed out");
    } else if (message == QStringLiteral("CANCELLING")) {
        queuedTimeoutNotice_.clear();
        recognitionProcessingActive_ = false;
        phase_ = Phase::Cancelling;
        message_ = tr("Cancelling");
    } else if (message == QStringLiteral("IDLE") || message == QStringLiteral("HIDE_TOOLTIP")) {
        processingFinished = message == QStringLiteral("IDLE") && recognitionProcessingActive_;
        recognitionProcessingActive_ = false;
        if (phase_ != Phase::NoSpeech && phase_ != Phase::MicrophoneBusy
            && phase_ != Phase::InputFieldRequired && phase_ != Phase::RecordingTimeout
            && phase_ != Phase::PolishTimeout) {
            phase_ = Phase::Idle;
            message_.clear();
        }
    } else {
        return false;
    }

    if (phase_ != Phase::Recording || previousPhase != Phase::Recording) resetAudioLevel();
    if (phase_ == Phase::MicrophoneBusy || phase_ == Phase::InputFieldRequired
        || phase_ == Phase::NoSpeech || phase_ == Phase::RecordingTimeout
        || phase_ == Phase::PolishTimeout) {
        if (message != QStringLiteral("IDLE") && message != QStringLiteral("HIDE_TOOLTIP")) {
            noticeTimer_.start();
        }
    } else if (phase_ != Phase::Recording) {
        noticeTimer_.stop();
    }
    if (phase_ == Phase::Recording && previousPhase != Phase::Recording) {
        recordingClock_.start();
        recordingClockTimer_.start();
        emit recordingDurationChanged();
    } else if (phase_ != Phase::Recording) {
        stopRecordingClock();
    }

    if (phase_ != Phase::Idle) {
        hintRequested_ = false;
    }

    updateHint();
    publish();
    if (processingFinished) emit recognitionProcessingFinished();
    return true;
}

void CapsuleController::setAudioLevel(double level, const QVariantList& waveform)
{
    // Replace one complete snapshot; never shift amplitudes from older inputs.
    const auto levels = level <= 0
        ? QVariantList{0.0, 0.0, 0.0, 0.0, 0.0,
                     0.0, 0.0, 0.0, 0.0, 0.0}
        : (waveform.isEmpty() ? QVariantList{level, level, level, level, level,
                                              level, level, level, level, level} : waveform);
    if (levels != audioLevels_) {
        audioLevels_ = levels;
        emit audioLevelsChanged();
    }
    if (audioLevel_ != level) {
        audioLevel_ = level;
        emit audioLevelChanged();
    }
}

QString CapsuleController::recordingDuration() const
{
    const auto tenths = recordingClock_.isValid() ? recordingClock_.elapsed() / 100 : 0;
    if (tenths > 600) return QStringLiteral("60s +");
    return QStringLiteral("%1.%2s").arg(tenths / 10).arg(tenths % 10);
}

void CapsuleController::stopRecordingClock()
{
    recordingClockTimer_.stop();
    recordingClock_.invalidate();
    emit recordingDurationChanged();
}

void CapsuleController::resetAudioLevel()
{
    audioLevelTimer_.stop();
    setAudioLevel(0);
}

bool CapsuleController::applyFocusMessage(const QString &verb, const QString &geometry) {
    if (verb == QStringLiteral("TYPED")) {
        hintRequested_ = false;
        updateHint();
        return true;
    }

    QScreen *previousScreen = capsuleVisible() ? capsuleScreen() : nullptr;
    if (verb == QStringLiteral("BLUR")) {
        focused_ = false;
        caret_ = QRect();
        reportedCaret_ = QRect();
        anchoredAtPress_ = false;
        hintRequested_ = false;
        updateHint();
        if (previousScreen && previousScreen != capsuleScreen()) {
            schedulePlacementUpdate();
        }
        emit inputFocusChanged(false, QRect());
        return true;
    }

    QRect caret;
    const QStringList fields = geometry.split(QLatin1Char(' '), Qt::SkipEmptyParts);
    if (fields.size() == 4) {
        bool ok[4] = {};
        const int x = fields.at(0).toInt(&ok[0]);
        const int y = fields.at(1).toInt(&ok[1]);
        const int width = fields.at(2).toInt(&ok[2]);
        const int height = fields.at(3).toInt(&ok[3]);
        if (ok[0] && ok[1] && ok[2] && ok[3] && width >= 0 && height > 0) {
            caret = echoflow::nativeToLogical(QRect(x, y, width, height));
        }
    }

    if (verb == QStringLiteral("FOCUS") || verb == QStringLiteral("REFOCUS")) {
        focused_ = true;
        // REFOCUS is a repeat focus inside a program that already showed
        // its one hint: it refreshes geometry but never requests another.
        if (verb == QStringLiteral("FOCUS")) {
            hintRequested_ = true;
        }
        hintTimer_.stop();
        reportedCaret_ = caret;
        lastFocusAt_ = clock_.elapsed();
        caret_ = recentPress() ? caretAtPress() : caret;
    } else if (!focused_) {
        return true;
    } else if (anchoredAtPress_ && caret == reportedCaret_) {
        // Chromium repeats its stale focus-time caret even after reporting
        // the real one; keep the press anchor until a new position arrives.
        return true;
    } else {
        reportedCaret_ = caret;
        caret_ = caret;
        anchoredAtPress_ = false;
    }
    updateHint();
    if (previousScreen && previousScreen != capsuleScreen()) {
        schedulePlacementUpdate();
    }
    emit inputFocusChanged(true, caret_);
    return true;
}

void CapsuleController::notePointerPress(QPoint position) {
    lastPress_ = position;
    lastPressAt_ = clock_.elapsed();
    // The press can arrive over D-Bus after Fcitx already reported focus.
    if (focused_ && lastFocusAt_ >= 0 && lastPressAt_ - lastFocusAt_ <= kClickFocusWindowMs) {
        QScreen *previousScreen = capsuleVisible() ? capsuleScreen() : nullptr;
        caret_ = caretAtPress();
        updateHint();
        if (previousScreen && previousScreen != capsuleScreen()) {
            schedulePlacementUpdate();
        }
        emit inputFocusChanged(true, caret_);
    }
}

bool CapsuleController::recentPress() const {
    return lastPressAt_ >= 0 && clock_.elapsed() - lastPressAt_ <= kClickFocusWindowMs;
}

QRect CapsuleController::caretAtPress() {
    if (!hasCaret(reportedCaret_)) {
        // No caret at all (e.g. a password field): nothing to anchor.
        anchoredAtPress_ = false;
        return reportedCaret_;
    }
    if (caretNearPress(reportedCaret_)) {
        // The press landed on this caret's line, its field's padding, or the
        // empty space below the last line: it moved the caret itself, so the
        // report is fresher than the raw press point.
        anchoredAtPress_ = false;
        return reportedCaret_;
    }
    // Chromium keeps reporting the previous field's caret when focus moves
    // between its inputs, and only corrects it once the user types.
    anchoredAtPress_ = true;
    const int height = reportedCaret_.height();
    return QRect(lastPress_.x(), lastPress_.y() - height / 2, 0, height);
}

bool CapsuleController::caretNearPress(const QRect &caret) const {
    return caret
        .adjusted(-kCaretNearX, -kCaretNearAbove, kCaretNearX, kCaretNearBelow)
        .contains(lastPress_);
}

void CapsuleController::requestToggle() {
    sendCommand_("CTRL_DOWN");
}

void CapsuleController::requestCancel() {
    sendCommand_("CANCEL");
}

QPoint CapsuleController::placeBesideCaret(const QRect &caret, int height) {
    QScreen *screen = QGuiApplication::screenAt(caret.center());
    if (!screen) {
        screen = QGuiApplication::primaryScreen();
    }
    int x = caret.left();
    int y = caret.bottom() + 1 + kCaretGap;
    if (screen) {
        const QRect available = screen->availableGeometry();
        if (y + height > available.bottom() + 1) {
            y = caret.top() - kCaretGap - height;
        }
        x = qMax(x, available.left());
    }
    return QPoint(x, y);
}

void CapsuleController::updateHint() {
    hintPublishTimer_.start();
}

void CapsuleController::setShortcutHint(QString text) {
    shortcutHint_ = std::move(text);
    updateHint();
}

void CapsuleController::publishHint() {
    const QString text = shortcutHint_.isNull()
        ? (longPressHint_ ? tr("Hold the left mouse button or right Ctrl to talk")
                          : tr("Hold right Ctrl to talk"))
        : shortcutHint_;
    const bool visible = voiceUiEnabled_ && hintRequested_ && focusHintEnabled_ && !persistent_
        && phase_ == Phase::Idle && focused_ && hasCaret(caret_) && !text.isEmpty();
    const QPoint position = visible ? placeBesideCaret(caret_, kHintHeight) : hintPosition_;

    if (!visible) {
        hintTimer_.stop();
    } else if (!hintTimer_.isActive()) {
        hintTimer_.start();
    }

    if (visible == hintVisible_ && text == hintText_ && position == hintPosition_) {
        return;
    }
    hintVisible_ = visible;
    hintText_ = text;
    hintPosition_ = position;
    emit hintChanged(hintVisible_, hintText_, hintPosition_.x(), hintPosition_.y());
}

bool CapsuleController::capsuleVisible() const {
    if (!voiceUiEnabled_) return false;
    return persistent_ || phase_ == Phase::Recording || phase_ == Phase::Transcribing
        || phase_ == Phase::Polishing || phase_ == Phase::MicrophoneBusy
        || phase_ == Phase::InputFieldRequired || phase_ == Phase::NoSpeech
        || phase_ == Phase::RecordingTimeout || phase_ == Phase::PolishTimeout;
}

QScreen *CapsuleController::capsuleScreen() const {
    if (focused_ && hasCaret(caret_)) {
        if (auto *screen = QGuiApplication::screenAt(caret_.center())) {
            return screen;
        }
    }
    return QGuiApplication::primaryScreen();
}

void CapsuleController::schedulePlacementUpdate() {
    if (capsuleVisible()) {
        // Coalesce blur/refocus and changes from a single output layout update.
        placementTimer_.start();
    }
}

void CapsuleController::publish() {
    placementTimer_.stop();
    if (loggedPhase_ != phase_) {
        qCInfo(echoFlowUiLog) << "Capsule phase changed:" << phaseName(loggedPhase_)
                              << "->" << phaseName(phase_);
        loggedPhase_ = phase_;
    }
    const bool visible = capsuleVisible();
    bool hasPosition = false;
    int moveX = 0;
    int moveY = 0;
    if (QScreen *screen = capsuleScreen()) {
        const QRect available = screen->availableGeometry();
        hasPosition = true;
        moveX = available.left() + available.width() / 2;
        moveY = available.bottom() - available.height() / kCapsuleBottomDivisor;
        if (visible) {
            emit capsulePlacementChanged(screen, QPoint(moveX, moveY));
        }
    }

    emit capsuleChanged(visible, phaseName(phase_), message_,
                        hasPosition, moveX, moveY);
}
