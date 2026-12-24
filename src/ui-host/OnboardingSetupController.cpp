// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "OnboardingSetupController.h"

#include "OnboardingState.h"
#include "Logging.h"

#include <algorithm>
#include <QCoreApplication>
#include <QDebug>
#include <QDir>

namespace {

QString setupItemName(SetupItem item)
{
    switch (item) {
    case SetupItem::Model: return QStringLiteral("model");
    case SetupItem::UiAutostart: return QStringLiteral("ui_autostart");
    case SetupItem::Service: return QStringLiteral("service");
    case SetupItem::Fcitx: return QStringLiteral("fcitx");
    }
    return QStringLiteral("unknown");
}

QString setupStateName(SetupItemState state)
{
    switch (state) {
    case SetupItemState::Pending: return QStringLiteral("pending");
    case SetupItemState::Running: return QStringLiteral("running");
    case SetupItemState::Succeeded: return QStringLiteral("succeeded");
    case SetupItemState::Failed: return QStringLiteral("failed");
    }
    return QStringLiteral("unknown");
}

} // namespace

OnboardingSetupController::OnboardingSetupController(ModelSetupSource *model,
                                                     SetupCommandRunner *runner,
                                                     OnboardingState *state,
                                                     QObject *parent)
    : QObject(parent)
    , model_(model)
    , runner_(runner)
    , state_(state)
{
    itemStates_.fill(SetupItemState::Pending);

    connect(model_, &ModelSetupSource::progress, this,
            [this](const QString &modelId, qint64 done, qint64 total) {
        if (modelId == downloadingModelId_) {
            progressDone_ = done;
            progressTotal_ = total;
            emit progressChanged(done, total);
        }
        // High-frequency byte progress must NOT emit viewStateChanged(),
        // which would rebuild the entire models Repeater in QML.  Instead,
        // emit a dedicated per-model signal so only the matching delegate
        // updates its local progress values.
        emit modelProgressChanged(modelId, done, total);
    });
    connect(model_, &ModelSetupSource::finished, this,
            [this](const QString &modelId, bool ok, const QString &error) {
        if (modelId != downloadingModelId_
            || itemState(SetupItem::Model) != SetupItemState::Running) {
            emit viewStateChanged();
            return;
        }
        downloadingModelId_.clear();
        setItemState(SetupItem::Model,
                     ok ? SetupItemState::Succeeded : SetupItemState::Failed,
                     ok ? QString() : error);
        if (ok) {
            const auto choices = model_->modelChoices();
            bool hasDownloadedSelected = false;
            for (const auto &choice : choices) {
                const auto m = choice.toMap();
                if (m.value(QStringLiteral("downloaded")).toBool()
                    && m.value(QStringLiteral("selected")).toBool()) {
                    hasDownloadedSelected = true;
                    break;
                }
            }
            if (!hasDownloadedSelected) {
                model_->setSelectedModelId(modelId);
                emit modelAutoSelected(modelId);
                emit viewStateChanged();
            }
        }
        if (ok && serviceStartAfterModel_) {
            serviceStartAfterModel_ = false;
            if (initialProbesRemaining_ > 0) {
                serviceReloadRequested_ = true;
            } else {
                startService(QStringLiteral("service-after-model"));
            }
        }
        checkForCompletion();
    });
    connect(model_, &ModelSetupSource::downloadStateChanged, this,
            [this](const QString &) {
        emit viewStateChanged();
    });
    connect(runner_, &SetupCommandRunner::finished, this,
            &OnboardingSetupController::handleCommandFinished);

    if (state_->isComplete()) {
        itemStates_.fill(SetupItemState::Succeeded);
        complete_ = true;
        return;
    }
    beginReconstruction();
}

SetupItemState OnboardingSetupController::itemState(SetupItem item) const
{
    return itemStates_.at(indexOf(item));
}

QString OnboardingSetupController::itemError(SetupItem item) const
{
    return itemErrors_.at(indexOf(item));
}

qint64 OnboardingSetupController::progressDone() const
{
    return progressDone_;
}

qint64 OnboardingSetupController::progressTotal() const
{
    return progressTotal_;
}

bool OnboardingSetupController::isRunning() const
{
    return std::any_of(itemStates_.cbegin(), itemStates_.cend(),
                       [](SetupItemState state) {
        return state == SetupItemState::Running;
    });
}

bool OnboardingSetupController::isComplete() const
{
    return complete_;
}

bool OnboardingSetupController::hasStarted() const
{
    return started_;
}

QString OnboardingSetupController::aggregateError() const
{
    return aggregateError_;
}

QString OnboardingSetupController::selectedModelId() const
{
    return model_->selectedModelId();
}

QVariantList OnboardingSetupController::modelChoices() const
{
    return model_->modelChoices();
}

bool OnboardingSetupController::beginModelDownload(const QString &modelId)
{
    if (started_ || itemState(SetupItem::Model) == SetupItemState::Running) {
        return false;
    }
    if (model_->modelPresentFor(modelId)) {
        setItemState(SetupItem::Model, SetupItemState::Succeeded);
        emit viewStateChanged();
        return true;
    }
    serviceStartAfterModel_ = false;
    downloadingModelId_ = modelId;
    setItemState(SetupItem::Model, SetupItemState::Running);
    if (!model_->startDownloadFor(modelId)) {
        setItemState(SetupItem::Model, SetupItemState::Failed,
                     QStringLiteral("Unknown speech model"));
        return false;
    }
    emit viewStateChanged();
    return true;
}

void OnboardingSetupController::cancelModelDownload(const QString &modelId)
{
    if (!model_->downloadRunningFor(modelId)) return;
    model_->cancelDownloadFor(modelId);
    if (modelId == downloadingModelId_) {
        downloadingModelId_.clear();
        setItemState(SetupItem::Model, SetupItemState::Pending);
    }
    emit viewStateChanged();
}

int OnboardingSetupController::modelStateCode() const
{
    return static_cast<int>(itemState(SetupItem::Model));
}

int OnboardingSetupController::serviceStateCode() const
{
    return static_cast<int>(itemState(SetupItem::Service));
}

int OnboardingSetupController::fcitxStateCode() const
{
    return static_cast<int>(itemState(SetupItem::Fcitx));
}

QString OnboardingSetupController::modelError() const
{
    return itemError(SetupItem::Model);
}

QString OnboardingSetupController::serviceError() const
{
    return itemError(SetupItem::Service);
}

QString OnboardingSetupController::fcitxError() const
{
    return itemError(SetupItem::Fcitx);
}

bool OnboardingSetupController::hasFailure() const
{
    if (!aggregateError_.isEmpty()) return true;
    for (SetupItem item : {SetupItem::Model, SetupItem::UiAutostart,
                           SetupItem::Service, SetupItem::Fcitx}) {
        if (itemState(item) == SetupItemState::Failed) return true;
    }
    return false;
}

bool OnboardingSetupController::setSelectedModelId(const QString &modelId)
{
    const SetupItemState state = itemState(SetupItem::Model);
    if (state == SetupItemState::Running
        || (started_ && state == SetupItemState::Succeeded)) {
        emit viewStateChanged();
        return modelId == model_->selectedModelId();
    }
    if (!model_->setSelectedModelId(modelId)) {
        emit viewStateChanged();
        return false;
    }
    if (model_->modelPresent()) {
        setItemState(SetupItem::Model, SetupItemState::Succeeded);
    } else if (itemState(SetupItem::Model) == SetupItemState::Succeeded) {
        setItemState(SetupItem::Model, SetupItemState::Pending);
    }
    emit viewStateChanged();
    return true;
}

void OnboardingSetupController::start()
{
    if (complete_) {
        qCDebug(echoFlowUiLog) << "Ignoring onboarding start; setup is already complete";
        return;
    }
    const bool wasStarted = started_;
    started_ = true;
    if (initialProbesRemaining_ > 0) {
        startRequested_ = true;
        return;
    }
    if (wasStarted && isRunning()) {
        return;
    }
    if (!aggregateError_.isEmpty()) {
        aggregateError_.clear();
        emit aggregateErrorChanged({});
        emit viewStateChanged();
    }

    launchPendingSetup();
}

void OnboardingSetupController::launchPendingSetup()
{
    qCInfo(echoFlowUiLog) << "Starting onboarding setup";
    startRequested_ = false;

    for (SetupItem item : {SetupItem::Model, SetupItem::UiAutostart,
                           SetupItem::Fcitx}) {
        if (itemState(item) == SetupItemState::Pending
            || itemState(item) == SetupItemState::Failed) {
            startItem(item);
        }
    }
    if (itemState(SetupItem::Model) == SetupItemState::Succeeded
        && (itemState(SetupItem::Service) == SetupItemState::Pending
            || itemState(SetupItem::Service) == SetupItemState::Failed)) {
        startService(QStringLiteral("service"));
    }
    checkForCompletion();
}

void OnboardingSetupController::finishAndRestartFcitx()
{
    if (!complete_ || isRunning()) {
        return;
    }
    complete_ = false;
    finishRequested_ = true;
    startItem(SetupItem::Fcitx);
}

void OnboardingSetupController::retryFailed()
{
    if (isRunning()) {
        return;
    }
    if (!aggregateError_.isEmpty()) {
        aggregateError_.clear();
        emit aggregateErrorChanged({});
        emit viewStateChanged();
    }

    bool retried = false;
    for (SetupItem item : {SetupItem::Model, SetupItem::UiAutostart,
                           SetupItem::Fcitx}) {
        if (itemState(item) == SetupItemState::Failed) {
            startItem(item);
            retried = true;
        }
    }
    if (itemState(SetupItem::Model) == SetupItemState::Succeeded
        && (itemState(SetupItem::Service) == SetupItemState::Pending
            || itemState(SetupItem::Service) == SetupItemState::Failed)) {
        startService(QStringLiteral("service"));
        retried = true;
    }
    if (!retried) {
        checkForCompletion();
    }
}

std::size_t OnboardingSetupController::indexOf(SetupItem item)
{
    return static_cast<std::size_t>(item);
}

void OnboardingSetupController::beginReconstruction()
{
    if (model_->modelPresent()) {
        itemStates_[indexOf(SetupItem::Model)] = SetupItemState::Succeeded;
    } else if (model_->downloadRunningFor(model_->selectedModelId())) {
        itemStates_[indexOf(SetupItem::Model)] = SetupItemState::Running;
        downloadingModelId_ = model_->selectedModelId();
        serviceStartAfterModel_ = true;
    } else {
        serviceStartAfterModel_ = true;
    }

    itemStates_[indexOf(SetupItem::UiAutostart)] = SetupItemState::Pending;
    itemStates_[indexOf(SetupItem::Service)] = SetupItemState::Running;
    initialProbesRemaining_ = 1;
    runner_->run(QStringLiteral("service-initial-check"),
                 QStringLiteral("systemctl"),
                 {QStringLiteral("--user"), QStringLiteral("is-active"),
                  QStringLiteral("deepin-echoflow.socket")});
}

void OnboardingSetupController::startItem(SetupItem item)
{
    setItemState(item, SetupItemState::Running);
    switch (item) {
    case SetupItem::Model:
        if (model_->modelPresent()) {
            setItemState(item, SetupItemState::Succeeded);
        } else if (!model_->downloadRunningFor(model_->selectedModelId())) {
            serviceStartAfterModel_ = true;
            downloadingModelId_ = model_->selectedModelId();
            model_->startDownload();
        } else {
            downloadingModelId_ = model_->selectedModelId();
        }
        break;
    case SetupItem::UiAutostart:
        // The Dock plugin owns UI startup and D-Bus activation. The setup
        // checklist only records that the UI activation path is available.
        setItemState(SetupItem::UiAutostart, SetupItemState::Succeeded);
        checkForCompletion();
        break;
    case SetupItem::Service:
        startService(QStringLiteral("service"));
        break;
    case SetupItem::Fcitx:
        runner_->run(QStringLiteral("fcitx"), QStringLiteral("fcitx5"),
                     {QStringLiteral("-rd")});
        break;
    }
}

void OnboardingSetupController::startService(const QString &id)
{
    setItemState(SetupItem::Service, SetupItemState::Running);
    runner_->run(id,
                 QDir(QCoreApplication::applicationDirPath())
                     .filePath(QStringLiteral("deepin-echoflow-session-start")),
                 {QStringLiteral("--socket-only")});
}

void OnboardingSetupController::setItemState(SetupItem item,
                                             SetupItemState state,
                                             const QString &error)
{
    const bool wasRunning = isRunning();
    const std::size_t index = indexOf(item);
    if (itemStates_[index] == state && itemErrors_[index] == error) {
        return;
    }
    const SetupItemState previousState = itemStates_[index];
    itemStates_[index] = state;
    itemErrors_[index] = error;
    qCDebug(echoFlowUiLog) << "Onboarding step state:" << setupItemName(item)
                           << setupStateName(previousState) << "->" << setupStateName(state)
                           << (error.isEmpty() ? QString() : QStringLiteral("; error: ") + error);
    emit itemStateChanged(item, state, error);
    emit viewStateChanged();
    if (wasRunning != isRunning()) {
        emit runningChanged(isRunning());
    }
}

void OnboardingSetupController::handleCommandFinished(const QString &id,
                                                      bool ok,
                                                      const QString &error)
{
    SetupItem item;
    if (id == QStringLiteral("service-initial-check")) {
        item = SetupItem::Service;
        if (initialProbesRemaining_ <= 0
            || itemState(item) != SetupItemState::Running) {
            return;
        }
        setItemState(item, ok ? SetupItemState::Succeeded
                              : SetupItemState::Pending);
        --initialProbesRemaining_;
        if (initialProbesRemaining_ == 0) {
            if (serviceReloadRequested_) {
                serviceReloadRequested_ = false;
                startService(QStringLiteral("service-after-model"));
            }
            if (startRequested_) {
                launchPendingSetup();
            }
        }
        return;
    } else if (id == QStringLiteral("ui-autostart")) {
        item = SetupItem::UiAutostart;
        if (itemState(item) != SetupItemState::Running) {
            return;
        }
    } else if (id == QStringLiteral("service")
               || id == QStringLiteral("service-after-model")) {
        item = SetupItem::Service;
        if (itemState(item) != SetupItemState::Running) {
            return;
        }
        if (ok) {
            runner_->run(QStringLiteral("service-check"),
                         QStringLiteral("systemctl"),
                         {QStringLiteral("--user"), QStringLiteral("is-active"),
                          QStringLiteral("deepin-echoflow.socket")});
            return;
        }
    } else if (id == QStringLiteral("service-check")) {
        item = SetupItem::Service;
    } else if (id == QStringLiteral("fcitx")) {
        item = SetupItem::Fcitx;
    } else {
        return;
    }

    if (itemState(item) != SetupItemState::Running) {
        return;
    }
    setItemState(item, ok ? SetupItemState::Succeeded : SetupItemState::Failed,
                 ok ? QString() : error);
    checkForCompletion();
}

void OnboardingSetupController::checkForCompletion()
{
    if (complete_ || !aggregateError_.isEmpty() || !allItemsSucceeded()) {
        return;
    }

    QString error;
    if (!state_->markComplete(&error)) {
        aggregateError_ = error.isEmpty()
            ? QStringLiteral("Failed to save onboarding completion")
            : error;
        emit aggregateErrorChanged(aggregateError_);
        emit viewStateChanged();
        qCCritical(echoFlowUiLog) << "Failed to persist onboarding completion:" << aggregateError_;
        emit setupFailed(aggregateError_);
        return;
    }
    complete_ = true;
    emit viewStateChanged();
    qCInfo(echoFlowUiLog) << "Onboarding setup completed";
    emit setupComplete();
    if (finishRequested_) {
        finishRequested_ = false;
        emit readyToOpenSettings();
    }
}

bool OnboardingSetupController::allItemsSucceeded() const
{
    for (std::size_t i = 0; i < itemStates_.size(); ++i) {
        if (itemStates_[i] != SetupItemState::Succeeded) return false;
    }
    return true;
}
