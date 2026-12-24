// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "SettingsViewModel.h"

#include "EchoFlowSettings.h"
#include "ModelCatalog.h"
#include "ModelDownloadCoordinator.h"
#include "ModelRowWidget.h"
#include "VoiceShortcuts.h"

#include <QCoreApplication>
#include <QWindow>
#include <QQuickWindow>
#include <QWidget>
#include <QMap>
#include <QFile>
#include <QFileInfo>
#include <QSaveFile>
#include <QPointer>
#include <QUuid>
#include <QRegularExpression>
#include <utility>
#include <memory>

#include <DSettings>
#include <DSettingsOption>

namespace echoflow {
namespace {
QString translated(const QString &source) {
    const QByteArray utf8 = source.toUtf8();
    return QCoreApplication::translate("QObject", utf8.constData());
}
}

SettingsViewModel::SettingsViewModel(Dtk::Core::DSettings *settings, const QString &controlPath, QWidget *rowParent, QObject *parent)
    : QObject(parent), settings_(settings), controlPath_(controlPath),
      shortcutCapturePath_(QFileInfo(controlPath).absolutePath()
          + QStringLiteral("/deepin-echoflow-shortcut-capture")) {
    setShortcutCaptureGuard(createShortcutCaptureGuard(this));
    captureTimeout_ = new QTimer(this);
    captureTimeout_->setObjectName(QStringLiteral("shortcutCaptureTimeout"));
    captureTimeout_->setSingleShot(true);
    connect(captureTimeout_, &QTimer::timeout, this, [this] {
        if (activeShortcutCapture_.isEmpty()) return;
        const QString key = activeShortcutCapture_;
        cancelShortcutCapture(key);
        emit shortcutCaptureFinished(key, false, tr("Shortcut capture timed out. Choose a preset or try again."));
        emit shortcutCaptureUnavailable(key);
    });
    for (const auto &entry : modelCatalog()) {
        const QString id = QString::fromStdString(entry.id);
        auto *row = new ModelRowWidget(&entry, controlPath_, rowParent);
        row->hide();
        connect(row, &ModelRowWidget::statusChanged, this, &SettingsViewModel::modelsChanged);
        modelRows_.emplace(id, row);
    }
    for (const auto &entry : polishModelCatalog()) {
        const QString id = QString::fromStdString(entry.id);
        auto *row = new ModelRowWidget(&entry, controlPath_, rowParent);
        row->hide();
        connect(row, &ModelRowWidget::statusChanged, this, &SettingsViewModel::modelsChanged);
        modelRows_.emplace(id, row);
    }
    connect(settings_, &Dtk::Core::DSettings::valueChanged, this,
            [this](const QString &, const QVariant &) { emit valuesChanged(); });
    for (const QString &key : {QStringLiteral("basic.model.model_name"),
                               QStringLiteral("basic.polish.model_name"),
                               QStringLiteral("basic.interaction.keyboard_hold"),
                               QStringLiteral("basic.interaction.keyboard_hands_free")}) {
        if (auto option = settings_->option(key)) {
            connect(option, &Dtk::Core::DSettingsOption::dataChanged, this,
                    [this](const QString &, const QVariant &) { emit valuesChanged(); emit modelsChanged(); });
        }
    }
    if (auto option = settings_->option(QStringLiteral("basic.recording.source"))) {
        connect(option, &Dtk::Core::DSettingsOption::dataChanged, this,
                [this](const QString &, const QVariant &) { emit valuesChanged(); });
    }
    auto *downloads = ModelDownloadCoordinator::instance();
    connect(downloads, &ModelDownloadCoordinator::progress, this,
            [this](const QString &, qint64, qint64, const QString &) { emit modelProgressChanged(); });
    connect(downloads, &ModelDownloadCoordinator::stateChanged, this,
            [this](const QString &, DownloadState, const QString &) {
                refreshModelChoices();
                emit modelsChanged();
                emit valuesChanged();
            });
}

SettingsViewModel::~SettingsViewModel() {
    if (!activeShortcutCapture_.isEmpty()) cancelShortcutCapture(activeShortcutCapture_);
}

QVariant SettingsViewModel::value(const QString &key) const {
    const auto option = settings_ ? settings_->option(key) : nullptr;
    return option ? option->value() : QVariant();
}

QString SettingsViewModel::displayName(const QString &key) const {
    const auto option = settings_ ? settings_->option(key) : nullptr;
    return option ? translated(option->name()) : QString();
}

QVariantList SettingsViewModel::choices(const QString &key) const {
    QVariantList result;
    const auto option = settings_ ? settings_->option(key) : nullptr;
    if (!option) return result;
    const auto items = option->data(QStringLiteral("items")).toMap();
    const auto keys = items.value(QStringLiteral("keys")).toStringList();
    const auto names = items.value(QStringLiteral("values")).toStringList();
    for (qsizetype i = 0; i < keys.size(); ++i) {
        result.append(QVariantMap{{QStringLiteral("key"), keys[i]},
                                  {QStringLiteral("label"), translated(names.value(i, keys[i]))}});
    }
    return result;
}

void SettingsViewModel::setValue(const QString &key, const QVariant &value) {
    if (auto option = settings_ ? settings_->option(key) : nullptr) option->setValue(value);
}

bool SettingsViewModel::beginShortcutCapture(const QString &key) {
    if (key != QLatin1String(kKeyboardHoldKey)
        && key != QLatin1String(kKeyboardHandsFreeKey)) return false;
    if (!conflictKey_.isEmpty()) cancelShortcutConflict(conflictKey_);
    if (!pendingSystemKey_.isEmpty()) {
        const QString previous = pendingSystemKey_;
        cancelShortcutCapture(previous);
        emit shortcutCaptureFinished(previous, false, QString());
    }
    if (!activeShortcutCapture_.isEmpty()) {
        const QString previous = activeShortcutCapture_;
        cancelShortcutCapture(previous);
        emit shortcutCaptureFinished(previous, false, QString());
    }
    if (!captureGuard_) return false;
    activeShortcutCapture_ = key;
    activeCaptureToken_ = QUuid::createUuid().toString(QUuid::Id128);
    activeCaptureRecord_ = QByteArray::number(QCoreApplication::applicationPid()) + ' '
        + activeCaptureToken_.toUtf8() + ' ' + key.toUtf8();
    capturePreparing_ = true;
    captureTimeout_->start(10000);
    const auto result = captureGuard_->start(window_);
    if (result == ShortcutCaptureGuard::StartResult::Failed) {
        cancelShortcutCapture(key);
        emit shortcutCaptureFinished(key, false, tr("Could not capture the keyboard. Choose a preset or try again."));
        emit shortcutCaptureUnavailable(key);
        return false;
    }
    if (result == ShortcutCaptureGuard::StartResult::Active && !activateShortcutCapture()) {
        cancelShortcutCapture(key);
        emit shortcutCaptureFinished(key, false, tr("Could not start shortcut capture."));
        emit shortcutCaptureUnavailable(key);
        return false;
    }
    return true;
}

bool SettingsViewModel::activateShortcutCapture() {
    if (activeShortcutCapture_.isEmpty()) return false;
    QSaveFile request(shortcutCapturePath_);
    if (!request.open(QIODevice::WriteOnly)) return false;
    request.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner);
    if (request.write(activeCaptureRecord_) != activeCaptureRecord_.size() || !request.commit()) return false;
    capturePreparing_ = false;
    emit shortcutCaptureReady(activeShortcutCapture_);
    return true;
}

bool SettingsViewModel::shortcutCapturePreparing(const QString &key) const {
    return activeShortcutCapture_ == key && capturePreparing_;
}

void SettingsViewModel::setShortcutCaptureGuard(ShortcutCaptureGuard *guard) {
    if (!activeShortcutCapture_.isEmpty()) cancelShortcutCapture(activeShortcutCapture_);
    if (captureGuard_) disconnect(captureGuard_, nullptr, this, nullptr);
    captureGuard_ = guard;
    if (!captureGuard_) return;
    connect(captureGuard_, &ShortcutCaptureGuard::activated, this, [this] {
        if (!capturePreparing_ || activeShortcutCapture_.isEmpty()) return;
        const QString key = activeShortcutCapture_;
        if (!activateShortcutCapture()) {
            cancelShortcutCapture(key);
            emit shortcutCaptureFinished(key, false, tr("Could not start shortcut capture."));
            emit shortcutCaptureUnavailable(key);
        }
    });
    connect(captureGuard_, &ShortcutCaptureGuard::lost, this, [this] {
        if (activeShortcutCapture_.isEmpty()) return;
        const QString key = activeShortcutCapture_;
        cancelShortcutCapture(key);
        emit shortcutCaptureFinished(key, false, tr("Keyboard capture was interrupted. Choose a preset or try again."));
        emit shortcutCaptureUnavailable(key);
    });
}

void SettingsViewModel::cancelShortcutCapture(const QString &key) {
    const QString cancelledKey = key;
    if (pendingSystemKey_ == cancelledKey) {
        pendingSystemKey_.clear();
        ++systemQueryGeneration_;
    }
    if (activeShortcutCapture_ != cancelledKey) return;
    activeShortcutCapture_.clear();
    activeCaptureToken_.clear();
    const QByteArray record = std::exchange(activeCaptureRecord_, QByteArray{});
    capturePreparing_ = false;
    captureTimeout_->stop();
    if (captureGuard_) captureGuard_->stop();
    QFile request(shortcutCapturePath_);
    if (request.open(QIODevice::ReadOnly) && request.readAll() == record) request.remove();
}

void SettingsViewModel::setSystemShortcutQuery(SystemShortcutQuery query) {
    systemShortcutQuery_ = query ? std::move(query) : querySystemShortcut;
}

void SettingsViewModel::applyCapturedShortcut(const QString &key, const QString &token, const QString &shortcutId) {
    if (token.isEmpty() || token != activeCaptureToken_) return;
    applyShortcutCapture(key, shortcutId);
}

void SettingsViewModel::applyShortcutCapture(const QString &key, const QString &shortcutId) {
    if (key != activeShortcutCapture_ || capturePreparing_) return;
    if (key != QLatin1String(kKeyboardHoldKey) && key != QLatin1String(kKeyboardHandsFreeKey)) return;
    if (shortcutId == QLatin1String("invalid")) {
        cancelShortcutCapture(key);
        emit shortcutCaptureFinished(key, false, tr("This key cannot be used in a shortcut."));
        return;
    }
    cancelShortcutCapture(key);
    chooseShortcut(key, shortcutId);
}

void SettingsViewModel::chooseShortcut(const QString &key, const QString &shortcutId) {
    if (key != QLatin1String(kKeyboardHoldKey) && key != QLatin1String(kKeyboardHandsFreeKey)) return;
    if (!activeShortcutCapture_.isEmpty()) cancelShortcutCapture(activeShortcutCapture_);
    if (!conflictKey_.isEmpty()) cancelShortcutConflict(conflictKey_);
    if (!pendingSystemKey_.isEmpty()) cancelShortcutCapture(pendingSystemKey_);
    const auto parsed = voiceShortcutFromId(shortcutId.toStdString(), static_cast<VoiceShortcut>(~0u));
    if (parsed == static_cast<VoiceShortcut>(~0u)) return;
    const QString otherKey = key == QLatin1String(kKeyboardHoldKey)
        ? QString::fromLatin1(kKeyboardHandsFreeKey) : QString::fromLatin1(kKeyboardHoldKey);
    const auto other = voiceShortcutFromId(settings_->value(otherKey).toString().toStdString(), VoiceShortcut::None);
    if (voiceShortcutsConflict(parsed, other)) {
        conflictKey_ = key;
        conflictShortcut_ = shortcutId;
        conflictOtherKey_ = otherKey;
        emit shortcutCaptureFinished(key, false, QCoreApplication::translate("SettingsOptionRow", "This shortcut is already assigned."));
        emit shortcutConflict(key, shortcutId, otherKey);
        return;
    }
    if (parsed == VoiceShortcut::None) {
        setValue(key, shortcutId);
        emit shortcutCaptureFinished(key, true, QString());
    } else {
        checkSystemShortcut(key, shortcutId);
    }
}

bool SettingsViewModel::chooseShortcutText(const QString &key, const QString &text) {
    if (key != QLatin1String(kKeyboardHoldKey) && key != QLatin1String(kKeyboardHandsFreeKey)) return false;
    QString source = text.trimmed();
    if (source.isEmpty()) return false;
    const bool plusKey = source.endsWith(QLatin1Char('+')) && source.count(QLatin1Char('+')) >= 2;
    if (source.endsWith(QLatin1Char('+')) && !plusKey) return false;
    if (plusKey) source.chop(1);
    if (source.contains(QRegularExpression(QStringLiteral("\\+\\s*\\+")))) return false;
    QStringList parts = source.split(QRegularExpression(QStringLiteral("\\s*\\+\\s*")), Qt::SkipEmptyParts);
    if (plusKey) parts << QStringLiteral("+");
    if (parts.isEmpty()) return false;
    unsigned modifiers = 0;
    unsigned keySym = 0;
    for (const QString &part : parts) {
        const QString value = part.trimmed();
        VoiceShortcut modifier = VoiceShortcut::None;
        for (const auto &choice : kVoiceShortcutChoices) {
            if (choice.shortcut == VoiceShortcut::None || choice.shortcut == VoiceShortcut::Both) continue;
            const QString id = QString::fromLatin1(choice.id);
            QString english = id;
            english.replace(QLatin1Char('_'), QLatin1Char(' '));
            if (value.compare(voiceShortcutLabel(choice.shortcut), Qt::CaseInsensitive) == 0
                || value.compare(id, Qt::CaseInsensitive) == 0
                || value.compare(english, Qt::CaseInsensitive) == 0) {
                modifier = choice.shortcut;
                break;
            }
        }
        if (modifier != VoiceShortcut::None) {
            const unsigned bit = static_cast<unsigned>(modifier);
            if (keySym || (modifiers & bit)) return false;
            modifiers |= bit;
            continue;
        }
        if (keySym) return false;
        if (value.compare(QObject::tr("Space"), Qt::CaseInsensitive) == 0
            || value.compare(QLatin1String("Space"), Qt::CaseInsensitive) == 0) {
            keySym = ' ';
        } else if (value.size() == 1 && value.at(0).unicode() >= '!' && value.at(0).unicode() <= '~') {
            keySym = value.at(0).toLower().unicode();
        } else if (value.startsWith(QLatin1Char('F'), Qt::CaseInsensitive)) {
            bool ok = false;
            const unsigned number = value.mid(1).toUInt(&ok);
            if (!ok || number < 1 || number > kLastFunctionKey - kFirstFunctionKey + 1) return false;
            keySym = kFirstFunctionKey + number - 1;
        } else {
            return false;
        }
    }
    if (!modifiers && !isFunctionShortcutKey(keySym)) return false;
    chooseShortcut(key, QString::fromStdString(voiceShortcutId(makeVoiceShortcut(modifiers, keySym))));
    return true;
}

void SettingsViewModel::checkSystemShortcut(const QString &key, const QString &shortcutId,
                                           const QString &replaceOtherKey) {
    const auto parsed = voiceShortcutFromId(shortcutId.toStdString(), VoiceShortcut::None);
    const QStringList accelerators = systemShortcutAccelerators(parsed);
    if (accelerators.isEmpty()) {
        emit shortcutCaptureFinished(key, false, tr("Cannot check this shortcut against system shortcuts."));
        return;
    }
    const QString originalOtherValue = replaceOtherKey.isEmpty() ? QString() : value(replaceOtherKey).toString();
    const QString originalTargetValue = value(key).toString();
    pendingSystemKey_ = key;
    const quint64 generation = ++systemQueryGeneration_;
    emit systemShortcutCheckStarted(key);
    QPointer<SettingsViewModel> self(this);
    const auto remaining = std::make_shared<qsizetype>(accelerators.size());
    const auto unavailable = std::make_shared<bool>(false);
    for (const QString &accelerator : accelerators) {
        if (!self || self->systemQueryGeneration_ != generation || self->pendingSystemKey_ != key) break;
        systemShortcutQuery_(accelerator, this,
        [self, key, shortcutId, replaceOtherKey, originalOtherValue, originalTargetValue, generation, remaining, unavailable](SystemShortcutResult result) {
            if (!self || self->systemQueryGeneration_ != generation || self->pendingSystemKey_ != key) return;
            if (result.unavailable || (result.success && result.name.isEmpty())) {
                *unavailable = *unavailable || result.unavailable;
                if (--*remaining > 0) return;
                result = {true, {}, *unavailable};
            }
            self->pendingSystemKey_.clear();
            if (self->value(key).toString() != originalTargetValue) {
                emit self->shortcutCaptureFinished(key, false, self->tr("The shortcut changed. Try again."));
                return;
            }
            if (!result.success) {
                emit self->shortcutCaptureFinished(key, false, self->tr("Could not check system shortcuts. Try again."));
                return;
            }
            if (!result.name.isEmpty()) {
                self->conflictKey_ = key;
                self->conflictShortcut_ = shortcutId;
                self->conflictOtherKey_.clear();
                emit self->shortcutCaptureFinished(key, false, QString());
                emit self->systemShortcutConflict(key, shortcutId, result.name);
                return;
            }
            if (replaceOtherKey.isEmpty()) {
                const QString otherKey = key == QLatin1String(kKeyboardHoldKey)
                    ? QString::fromLatin1(kKeyboardHandsFreeKey) : QString::fromLatin1(kKeyboardHoldKey);
                const auto other = voiceShortcutFromId(self->value(otherKey).toString().toStdString(), VoiceShortcut::None);
                const auto proposed = voiceShortcutFromId(shortcutId.toStdString(), VoiceShortcut::None);
                if (voiceShortcutsConflict(proposed, other)) {
                    self->conflictKey_ = key;
                    self->conflictShortcut_ = shortcutId;
                    self->conflictOtherKey_ = otherKey;
                    emit self->shortcutCaptureFinished(key, false, QString());
                    emit self->shortcutConflict(key, shortcutId, otherKey);
                    return;
                }
            }
            if (!replaceOtherKey.isEmpty()) {
                const QString currentValue = self->value(replaceOtherKey).toString();
                const auto current = voiceShortcutFromId(currentValue.toStdString(), VoiceShortcut::None);
                const auto proposed = voiceShortcutFromId(shortcutId.toStdString(), VoiceShortcut::None);
                if (voiceShortcutsConflict(proposed, current)) {
                    if (currentValue != originalOtherValue) {
                        emit self->shortcutCaptureFinished(key, false, self->tr("The conflicting shortcut changed. Try again."));
                        return;
                    }
                    self->setValue(replaceOtherKey, QStringLiteral("none"));
                }
            }
            self->setValue(key, shortcutId);
            emit self->shortcutCaptureFinished(key, true, *unavailable
                ? self->tr("System shortcuts could not be checked on this system.") : QString());
        });
    }
}

QString SettingsViewModel::shortcutLabel(const QString &shortcutId) const {
    return voiceShortcutLabel(voiceShortcutFromId(shortcutId.toStdString(), VoiceShortcut::None));
}

void SettingsViewModel::cancelShortcutConflict(const QString &key) {
    if (conflictKey_ != key) return;
    const QString clearedKey = key;
    conflictKey_.clear();
    conflictShortcut_.clear();
    conflictOtherKey_.clear();
    emit shortcutConflictCleared(clearedKey);
}

void SettingsViewModel::replaceShortcutConflict(const QString &key) {
    if (conflictKey_ != key || conflictOtherKey_.isEmpty()) return;
    const QString shortcut = conflictShortcut_;
    const QString otherKey = conflictOtherKey_;
    cancelShortcutConflict(key);
    checkSystemShortcut(key, shortcut, otherKey);
}

QVariantList SettingsViewModel::models(bool polish) const {
    QVariantList result;
    const auto &catalog = polish ? polishModelCatalog() : modelCatalog();
    auto *settings = EchoFlowSettings::instance();
    auto *coordinator = ModelDownloadCoordinator::instance();
    for (const auto &entry : catalog) {
        const QString id = QString::fromStdString(entry.id);
        const auto snapshot = coordinator->snapshot(id);
        const bool installed = isModelPresent(settings->modelDirectory(entry), entry);
        bool canUninstall = polish;
        if (!polish) {
            for (const auto &candidate : catalog) {
                const auto candidateId = QString::fromStdString(candidate.id);
                if (candidate.id != entry.id
                    && isModelPresent(settings->modelDirectory(candidate), candidate)
                    && coordinator->snapshot(candidateId).state != DownloadState::Downloading) {
                    canUninstall = true;
                    break;
                }
            }
        }
        QString progress;
        if (snapshot.state == DownloadState::Downloading) {
            if (snapshot.total > 0) {
                progress = QStringLiteral("%1 MB / %2 MB").arg(snapshot.done / (1024.0 * 1024.0), 0, 'f', 1)
                    .arg(snapshot.total / (1024.0 * 1024.0), 0, 'f', 1);
            } else {
                progress = QStringLiteral("%1 MB").arg(snapshot.done / (1024.0 * 1024.0), 0, 'f', 1);
            }
        }
        result.append(QVariantMap{{QStringLiteral("id"), id},
                                  {QStringLiteral("name"), QString::fromStdString(entry.displayName)},
                                  {QStringLiteral("installed"), installed},
                                  {QStringLiteral("downloading"), snapshot.state == DownloadState::Downloading},
                                  {QStringLiteral("progress"), progress},
                                  {QStringLiteral("progressValue"), snapshot.total > 0
                                      ? qBound(0.0, double(snapshot.done) / double(snapshot.total), 1.0) : 0.0},
                                  {QStringLiteral("progressIndeterminate"), snapshot.total <= 0},
                                  {QStringLiteral("canUninstall"), canUninstall},
                                  {QStringLiteral("error"), snapshot.state == DownloadState::Failed ? snapshot.error
                                      : (snapshot.state == DownloadState::Downloading ? QString() : modelRows_.at(id)->statusText())}});
    }
    return result;
}

QVariantMap SettingsViewModel::modelInfo(const QString &id) const {
    for (const bool polish : {false, true}) {
        for (const QVariant &item : models(polish)) {
            const QVariantMap info = item.toMap();
            if (info.value(QStringLiteral("id")).toString() == id) return info;
        }
    }
    return {};
}

void SettingsViewModel::modelAction(const QString &id, const QString &action) {
    auto it = modelRows_.find(id);
    if (it == modelRows_.end()) return;
    if (action == QLatin1String("download")) QMetaObject::invokeMethod(it->second, "onClicked");
    else if (action == QLatin1String("cancel")) ModelDownloadCoordinator::instance()->cancel(id);
    else if (action == QLatin1String("uninstall")) QMetaObject::invokeMethod(it->second, "uninstall");
    else if (action == QLatin1String("uninstallConfirmed")) QMetaObject::invokeMethod(it->second, "uninstallConfirmed");
}

void SettingsViewModel::openUsageGuide() { emit usageGuideRequested(); }

void SettingsViewModel::setWindow(QQuickWindow *window) {
    if (window_) disconnect(window_, nullptr, this, nullptr);
    window_ = window;
    if (window_) {
        connect(window_, &QQuickWindow::activeChanged, this, [this] {
            if (window_ && !window_->isActive()) stopCaptureOnWindowFocusLoss();
        });
        connect(window_, &QQuickWindow::visibleChanged, this, [this](bool visible) {
            if (!visible) stopCaptureOnWindowFocusLoss();
        });
    }
    for (const auto &row : modelRows_) row.second->setDialogWindow(window);
}

void SettingsViewModel::stopCaptureOnWindowFocusLoss() {
    if (activeShortcutCapture_.isEmpty()) return;
    const QString key = activeShortcutCapture_;
    cancelShortcutCapture(key);
    emit shortcutCaptureFinished(key, false, QString());
}

void SettingsViewModel::closeWindow() {
    if (window_) window_->close();
}

void SettingsViewModel::minimizeWindow() {
    if (window_) window_->showMinimized();
}

void SettingsViewModel::toggleMaximizeWindow() {
    if (!window_) return;
    if (window_->visibility() == QWindow::Maximized) window_->showNormal();
    else window_->showMaximized();
}

void SettingsViewModel::startWindowMove() {
    if (window_) window_->startSystemMove();
}

void SettingsViewModel::refreshModelChoices() {
    EchoFlowSettings::instance()->refreshModelNameItems();
}

} // namespace echoflow
