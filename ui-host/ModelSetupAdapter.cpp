// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "ModelSetupAdapter.h"

#include <QDir>
#include <QVariantMap>
#include <QVariantMap>

#include <filesystem>
#include <stdexcept>
#include <utility>

namespace {

constexpr auto kDefaultModelId = "qwen3-asr-0.6b";

const echoflow::ModelEntry &defaultModel()
{
    return *echoflow::findModel(kDefaultModelId);
}

const echoflow::ModelEntry &modelForId(const QString &id)
{
    const auto *entry = echoflow::findModel(id.toStdString());
    return entry ? *entry : defaultModel();
}

}  // namespace

ModelSetupAdapter::ModelSetupAdapter(QString configDir,
                                     MirrorProvider mirrorProvider,
                                     SnapshotProvider snapshotProvider,
                                     StartDownload startDownload,
                                     QObject *parent)
    : ModelSetupSource(parent),
      configDir_(std::move(configDir)),
      mirrorProvider_(std::move(mirrorProvider)),
      snapshotProvider_(std::move(snapshotProvider)),
      startDownload_(std::move(startDownload))
{
    if (!mirrorProvider_) {
        throw std::invalid_argument("mirror provider is required");
    }
    if (!snapshotProvider_) {
        throw std::invalid_argument("snapshot provider is required");
    }
    if (!startDownload_) {
        throw std::invalid_argument("start download callback is required");
    }
}

ModelSetupAdapter::ModelSetupAdapter(QString configDir, QString mirror,
                                     SnapshotProvider snapshotProvider,
                                     StartDownload startDownload,
                                     QObject *parent)
    : ModelSetupAdapter(
          std::move(configDir),
          [mirror = std::move(mirror)] { return mirror; },
          std::move(snapshotProvider), std::move(startDownload), parent)
{
}

ModelSetupAdapter::ModelSetupAdapter(QString configDir,
                                     MirrorProvider mirrorProvider,
                                     QObject *parent)
    : ModelSetupAdapter(
          std::move(configDir), std::move(mirrorProvider),
          [coordinator = QPointer<echoflow::ModelDownloadCoordinator>(
               echoflow::ModelDownloadCoordinator::instance())](const QString &id) {
              return coordinator ? coordinator->snapshot(id)
                                 : echoflow::DownloadSnapshot{};
          },
          [coordinator = QPointer<echoflow::ModelDownloadCoordinator>(
               echoflow::ModelDownloadCoordinator::instance())](
              const echoflow::ModelEntry &entry, const QString &dir,
              const QString &baseUrl) {
              if (coordinator) {
                  coordinator->start(entry, dir, baseUrl);
              }
          },
          parent)
{
    observeCoordinator(echoflow::ModelDownloadCoordinator::instance());
}

ModelSetupAdapter::ModelSetupAdapter(QString configDir, QString mirror,
                                     QObject *parent)
    : ModelSetupAdapter(std::move(configDir),
                        [mirror = std::move(mirror)] { return mirror; }, parent)
{
}

QString ModelSetupAdapter::selectedModelId() const
{
    return modelId_;
}

bool ModelSetupAdapter::setSelectedModelId(const QString &modelId)
{
    if (!echoflow::findModel(modelId.toStdString())) {
        return false;
    }
    if (modelId == modelId_) {
        return true;
    }
    modelId_ = modelId;
    return true;
}

QVariantList ModelSetupAdapter::modelChoices() const
{
    QVariantList result;
    for (const auto &entry : echoflow::modelCatalog()) {
        const QString id = QString::fromStdString(entry.id);
        const QString dir = QDir(configDir_).filePath(id);
        const bool present = echoflow::isModelPresent(
            std::filesystem::path(dir.toStdString()), entry);
        const auto snapshot = snapshotProvider_(id);
        QVariantMap item;
        item.insert(QStringLiteral("id"), id);
        item.insert(QStringLiteral("name"), id == QStringLiteral("qwen3-asr-0.6b")
                    ? QStringLiteral("Qwen3-ASR-0.6B")
                    : QStringLiteral("Qwen3-ASR-1.7B"));
        item.insert(QStringLiteral("description"), id == QStringLiteral("qwen3-asr-0.6b")
                    ? tr("About 600 MB, good enough")
                    : tr("About 1.7 GB, better accuracy"));
        item.insert(QStringLiteral("downloaded"), present);
        item.insert(QStringLiteral("downloading"), snapshot.state
                    == echoflow::DownloadState::Downloading);
        item.insert(QStringLiteral("selected"), id == modelId_);
        item.insert(QStringLiteral("done"), snapshot.done);
        item.insert(QStringLiteral("total"), snapshot.total);
        item.insert(QStringLiteral("error"), snapshot.state == echoflow::DownloadState::Failed
                    ? snapshot.error : QString());
        result.append(item);
    }
    return result;
}

bool ModelSetupAdapter::modelPresent() const
{
    const auto &entry = modelForId(modelId_);
    const QString dir = QDir(configDir_).filePath(modelId_);
    return echoflow::isModelPresent(std::filesystem::path(dir.toStdString()), entry);
}

bool ModelSetupAdapter::modelPresentFor(const QString &modelId) const
{
    if (!echoflow::findModel(modelId.toStdString())) return false;
    const auto &entry = modelForId(modelId);
    const QString dir = QDir(configDir_).filePath(modelId);
    return echoflow::isModelPresent(std::filesystem::path(dir.toStdString()), entry);
}

bool ModelSetupAdapter::downloadRunning() const
{
    for (const auto &entry : echoflow::modelCatalog()) {
        const QString id = QString::fromStdString(entry.id);
        if (snapshotProvider_(id).state == echoflow::DownloadState::Downloading)
            return true;
    }
    return false;
}

void ModelSetupAdapter::startDownload()
{
    startDownloadFor(modelId_);
}

bool ModelSetupAdapter::startDownloadFor(const QString &modelId)
{
    if (!echoflow::findModel(modelId.toStdString())) return false;
    activeDownloadId_ = modelId;
    const auto &entry = modelForId(activeDownloadId_);
    const QString dir = QDir(configDir_).filePath(activeDownloadId_);
    const QString baseUrl = mirrorProvider_() == QStringLiteral("official")
                                ? QStringLiteral("https://huggingface.co")
                                : QStringLiteral("https://hf-mirror.com");
    startDownload_(entry, dir, baseUrl);
    return true;
}

void ModelSetupAdapter::cancelDownload()
{
    if (coordinator_ && !activeDownloadId_.isEmpty()) {
        coordinator_->cancel(activeDownloadId_);
    }
}

void ModelSetupAdapter::cancelDownloadFor(const QString &id)
{
    if (coordinator_ && !id.isEmpty()) {
        coordinator_->cancel(id);
    }
}

void ModelSetupAdapter::observeCoordinator(
    echoflow::ModelDownloadCoordinator *coordinator)
{
    if (coordinator_ == coordinator) {
        return;
    }
    if (coordinator_) {
        disconnect(coordinator_, nullptr, this, nullptr);
    }
    coordinator_ = coordinator;
    if (!coordinator_) {
        return;
    }
    connect(coordinator_, &echoflow::ModelDownloadCoordinator::progress,
            this, &ModelSetupAdapter::handleProgress);
    connect(coordinator_, &echoflow::ModelDownloadCoordinator::stateChanged,
            this, &ModelSetupAdapter::handleStateChanged);
}

void ModelSetupAdapter::handleProgress(const QString &id, qint64 done,
                                       qint64 total, const QString &file)
{
    Q_UNUSED(id)
    Q_UNUSED(file)
    emit progress(done, total);
}

void ModelSetupAdapter::handleStateChanged(const QString &id,
                                           echoflow::DownloadState state,
                                           const QString &error)
{
    emit downloadStateChanged(id);
    if (state == echoflow::DownloadState::Succeeded) {
        emit downloadFinished(id, true);
        if (id == activeDownloadId_) {
            emit finished(true, {});
        }
    } else if (state == echoflow::DownloadState::Failed) {
        emit downloadFinished(id, false);
        if (id == activeDownloadId_) {
            emit finished(false, error);
        }
    }
}
