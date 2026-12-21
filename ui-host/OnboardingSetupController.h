// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "SetupCommandRunner.h"

#include <QObject>
#include <QString>
#include <QVariantList>

#include <array>

class OnboardingState;

enum class SetupItem { Model, UiAutostart, Service, Fcitx };
enum class SetupItemState { Pending, Running, Succeeded, Failed };

class ModelSetupSource : public QObject {
    Q_OBJECT
public:
    using QObject::QObject;

    virtual bool modelPresent() const = 0;
    virtual bool modelPresentFor(const QString &modelId) const { return modelPresent(); }
    virtual bool downloadRunning() const = 0;
    virtual bool downloadRunningFor(const QString &modelId) const { Q_UNUSED(modelId) return downloadRunning(); }
    virtual void startDownload() = 0;
    virtual QString selectedModelId() const { return QStringLiteral("qwen3-asr-0.6b"); }
    virtual bool setSelectedModelId(const QString &) { return true; }
    virtual QVariantList modelChoices() const { return {}; }
    virtual bool startDownloadFor(const QString &) { startDownload(); return true; }
    virtual void cancelDownload() {}
    virtual void cancelDownloadFor(const QString &modelId) { Q_UNUSED(modelId) cancelDownload(); }

signals:
    void progress(const QString &modelId, qint64 done, qint64 total);
    void finished(const QString &modelId, bool ok, const QString &error);
    void downloadStateChanged(const QString &modelId);
};

class OnboardingSetupController final : public QObject {
    Q_OBJECT
    Q_PROPERTY(QString selectedModelId READ selectedModelId NOTIFY viewStateChanged)
    Q_PROPERTY(QVariantList models READ modelChoices NOTIFY viewStateChanged)
    Q_PROPERTY(bool running READ isRunning NOTIFY viewStateChanged)
    Q_PROPERTY(bool complete READ isComplete NOTIFY viewStateChanged)
    Q_PROPERTY(bool started READ hasStarted NOTIFY viewStateChanged)
    Q_PROPERTY(bool failed READ hasFailure NOTIFY viewStateChanged)
    Q_PROPERTY(int modelState READ modelStateCode NOTIFY viewStateChanged)
    Q_PROPERTY(int serviceState READ serviceStateCode NOTIFY viewStateChanged)
    Q_PROPERTY(int fcitxState READ fcitxStateCode NOTIFY viewStateChanged)
    Q_PROPERTY(qint64 progressDone READ progressDone NOTIFY viewStateChanged)
    Q_PROPERTY(qint64 progressTotal READ progressTotal NOTIFY viewStateChanged)
    Q_PROPERTY(QString modelError READ modelError NOTIFY viewStateChanged)
    Q_PROPERTY(QString serviceError READ serviceError NOTIFY viewStateChanged)
    Q_PROPERTY(QString fcitxError READ fcitxError NOTIFY viewStateChanged)
    Q_PROPERTY(QString error READ aggregateError NOTIFY viewStateChanged)
public:
    OnboardingSetupController(ModelSetupSource *model,
                              SetupCommandRunner *runner,
                              OnboardingState *state,
                              QObject *parent = nullptr);

    SetupItemState itemState(SetupItem item) const;
    QString itemError(SetupItem item) const;
    qint64 progressDone() const;
    qint64 progressTotal() const;
    bool isRunning() const;
    bool isComplete() const;
    bool hasStarted() const;
    QString aggregateError() const;
    QString selectedModelId() const;
    QVariantList modelChoices() const;
    bool hasFailure() const;
    int modelStateCode() const;
    int serviceStateCode() const;
    int fcitxStateCode() const;
    QString modelError() const;
    QString serviceError() const;
    QString fcitxError() const;
    Q_INVOKABLE bool setSelectedModelId(const QString &modelId);
    Q_INVOKABLE bool beginModelDownload(const QString &modelId);
    Q_INVOKABLE void cancelModelDownload(const QString &modelId);

public slots:
    void start();
    void retryFailed();
    void finishAndRestartFcitx();

signals:
    void itemStateChanged(SetupItem item, SetupItemState state,
                          const QString &error);
    void progressChanged(qint64 done, qint64 total);
    void runningChanged(bool running);
    void aggregateErrorChanged(const QString &error);
    void setupComplete();
    void readyToOpenSettings();
    void setupFailed(const QString &error);
    void viewStateChanged();
    void modelProgressChanged(const QString &modelId, qint64 done, qint64 total);
    void modelAutoSelected(const QString &modelId);

private:
    static std::size_t indexOf(SetupItem item);
    void beginReconstruction();
    void launchPendingSetup();
    void startItem(SetupItem item);
    void startService(const QString &id);
    void setItemState(SetupItem item, SetupItemState state,
                      const QString &error = {});
    void handleCommandFinished(const QString &id, bool ok,
                               const QString &error);
    void checkForCompletion();
    bool allItemsSucceeded() const;

    ModelSetupSource *model_;
    SetupCommandRunner *runner_;
    OnboardingState *state_;
    std::array<SetupItemState, 4> itemStates_;
    std::array<QString, 4> itemErrors_;
    qint64 progressDone_ = 0;
    qint64 progressTotal_ = 0;
    bool complete_ = false;
    bool finishRequested_ = false;
    bool started_ = false;
    bool startRequested_ = false;
    bool serviceStartAfterModel_ = false;
    bool serviceReloadRequested_ = false;
    int initialProbesRemaining_ = 0;
    QString downloadingModelId_;
    QString aggregateError_;
};

Q_DECLARE_METATYPE(SetupItem)
Q_DECLARE_METATYPE(SetupItemState)
