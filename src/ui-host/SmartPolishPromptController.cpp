// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "SmartPolishPromptController.h"

#include <DSettings>
#include <DSettingsOption>
#include <QSettings>
#include <utility>

namespace {
const QString kPolishEnabled = QStringLiteral("basic.polish.enabled");
const QString kPolishModel = QStringLiteral("basic.polish.model_name");
const QString kDismissedKey = QStringLiteral("smart-polish-prompt/dont-remind");
}

SmartPolishPromptController::SmartPolishPromptController(
    Dtk::Core::DSettings *settings, QString statePath, QObject *parent)
    : QObject(parent), settings_(settings), statePath_(std::move(statePath))
{
    if (settings_) {
        if (auto model = settings_->option(kPolishModel)) {
            connect(model.data(), &Dtk::Core::DSettingsOption::dataChanged,
                    this, &SmartPolishPromptController::modelAvailabilityChanged);
        }
    }
}

bool SmartPolishPromptController::shouldShow() const
{
    if (!settings_) return false;
    QSettings state(statePath_, QSettings::IniFormat);
    if (state.value(kDismissedKey, false).toBool()) return false;

    const auto enabled = settings_->option(kPolishEnabled);
    return enabled && !enabled->value().toBool();
}

bool SmartPolishPromptController::modelInstalled() const
{
    if (!settings_) return false;
    const auto model = settings_->option(kPolishModel);
    if (!model) return false;
    const auto keys = model->data(QStringLiteral("items")).toMap()
                          .value(QStringLiteral("keys")).toStringList();
    return !keys.isEmpty();
}

void SmartPolishPromptController::enablePolishing()
{
    if (!settings_) return;
    if (!modelInstalled()) {
        emit settingsRequested();
        return;
    }
    if (auto option = settings_->option(kPolishEnabled)) option->setValue(true);
    settings_->sync();
    emit settingsChanged();
}

void SmartPolishPromptController::dontRemindAgain()
{
    QSettings state(statePath_, QSettings::IniFormat);
    state.setValue(kDismissedKey, true);
    state.sync();
}

