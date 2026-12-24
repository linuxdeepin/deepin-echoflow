// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "ModelDownloadCoordinator.h"
#include "OnboardingSetupController.h"

#include <QPointer>

#include <functional>

class ModelSetupAdapter final : public ModelSetupSource {
    Q_OBJECT
public:
    using MirrorProvider = std::function<QString()>;
    using SnapshotProvider =
        std::function<echoflow::DownloadSnapshot(const QString &)>;
    using StartDownload =
        std::function<void(const echoflow::ModelEntry &, const QString &,
                           const QString &)>;

    ModelSetupAdapter(QString configDir, MirrorProvider mirrorProvider,
                      SnapshotProvider snapshotProvider,
                      StartDownload startDownload,
                      QObject *parent = nullptr);
    ModelSetupAdapter(QString configDir, QString mirror,
                      SnapshotProvider snapshotProvider,
                      StartDownload startDownload,
                      QObject *parent = nullptr);
    ModelSetupAdapter(QString configDir, MirrorProvider mirrorProvider,
                      QObject *parent = nullptr);
    ModelSetupAdapter(QString configDir, QString mirror,
                      QObject *parent = nullptr);

    bool modelPresent() const override;
    bool modelPresentFor(const QString &modelId) const;
    bool downloadRunning() const override;
    bool downloadRunningFor(const QString &modelId) const override;
    void startDownload() override;
    QString selectedModelId() const override;
    bool setSelectedModelId(const QString &modelId) override;
    QVariantList modelChoices() const override;
    bool startDownloadFor(const QString &modelId) override;
    void cancelDownload() override;
    void cancelDownloadFor(const QString &modelId) override;

    void observeCoordinator(echoflow::ModelDownloadCoordinator *coordinator);

private slots:
    void handleProgress(const QString &id, qint64 done, qint64 total,
                        const QString &file);
    void handleStateChanged(const QString &id, echoflow::DownloadState state,
                            const QString &error);

private:
    QString configDir_;
    QString modelId_ = QStringLiteral("qwen3-asr-0.6b");
    QString activeDownloadId_ = QStringLiteral("qwen3-asr-0.6b");
    MirrorProvider mirrorProvider_;
    SnapshotProvider snapshotProvider_;
    StartDownload startDownload_;
    QPointer<echoflow::ModelDownloadCoordinator> coordinator_;
};
