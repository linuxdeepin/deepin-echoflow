// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "OnboardingSetupController.h"
#include "OnboardingState.h"
#include "ModelDownloadCoordinator.h"
#include "ModelSetupAdapter.h"
#include "SetupCommandRunner.h"

#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QRegularExpression>
#include <QSet>
#include <QSignalSpy>
#include <QTemporaryDir>
#include <QTest>
#include <QVariantMap>

#include <stdexcept>

class FakeModelSource final : public ModelSetupSource {
    Q_OBJECT
public:
    bool present = false;
    bool running = false;
    int starts = 0;
    QString selectedId = QStringLiteral("qwen3-asr-0.6b");
    QString downloadingForId;
    QString cancelledId;
    QSet<QString> presentModels;
    QVariantList modelChoicesData;

    bool modelPresent() const override { return present; }
    bool modelPresentFor(const QString &modelId) const override {
        if (presentModels.contains(modelId)) return true;
        if (modelId == selectedId) return present;
        return false;
    }
    bool downloadRunning() const override { return running; }
    bool downloadRunningFor(const QString &modelId) const override { return downloadingForId.isEmpty() ? running : (modelId == downloadingForId); }
    void startDownload() override
    {
        ++starts;
        running = true;
    }
    QString selectedModelId() const override { return selectedId; }
    bool setSelectedModelId(const QString &id) override
    {
        selectedId = id;
        return true;
    }
    QVariantList modelChoices() const override { return modelChoicesData; }
    void cancelDownloadFor(const QString &modelId) override {
        cancelledId = modelId;
        if (!downloadingForId.isEmpty() && modelId == downloadingForId) {
            downloadingForId.clear();
        }
        if (modelId == selectedId) {
            running = false;
        }
    }

    void reportProgress(qint64 done, qint64 total) { emit progress(selectedId, done, total); }
    void reportProgressFor(const QString &id, qint64 done, qint64 total) { emit progress(id, done, total); }
    void finish(bool ok, const QString &error = {})
    {
        running = false;
        present = ok;
        if (ok) presentModels.insert(selectedId);
        emit finished(selectedId, ok, error);
    }
    void finishFor(const QString &id, bool ok, const QString &error = {})
    {
        if (ok) presentModels.insert(id);
        emit finished(id, ok, error);
    }
};

class FakeCommandRunner final : public SetupCommandRunner {
    Q_OBJECT
public:
    struct Call {
        QString id;
        QString program;
        QStringList arguments;
    };

    QList<Call> calls;

    void run(const QString &id, const QString &program,
             const QStringList &arguments) override
    {
        calls.append({id, program, arguments});
    }

    void finish(const QString &id, bool ok, const QString &error = {})
    {
        emit finished(id, ok, error);
    }
};

class TestOnboardingSetupController : public QObject {
    Q_OBJECT
private slots:
    void allSuccessWritesCompletion();
    void partialFailureDoesNotComplete();
    void retryRunsOnlyFailedItems();
    void duplicateStartIsIgnoredWhileRunning();
    void modelSelectionIsLockedWhileSetupUsesTheModel();
    void reconstructsPresentAndRunningModel();
    void completedStateStartsReadyWithoutWork();
    void finishRestartsFcitxAndWaitsForSuccess();
    void reconstructionPreservesReadyItemsWithoutMutation();
    void reconstructionLeavesNotReadyItemsPending();
    void startRunsOnlyMissingReconstructedItems();
    void startPreservesRunningModelAndLaunchesOtherItems();
    void startDuringReconstructionIsQueued();
    void reconstructionTimeoutIsRecoverable();
    void canceledDownloadIsFailure();
    void persistenceFailureIsAggregateFailure();
    void commandsAndProbesAreExact();
    void reportsModelProgress();
    void processRunnerReportsSuccess();
    void processRunnerReportsNonzeroAndStderr();
    void processRunnerReportsNonzeroAndStdout();
    void processRunnerReportsFailedStart();
    void processRunnerRejectsDuplicateId();
    void processRunnerTimesOutAndReusesId();
    void modelAdapterDetectsPresentModel();
    void modelAdapterDetectsMissingModel();
    void modelAdapterMapsRetainedDownloadingSnapshot();
    void modelAdapterSelectsRequestedModelWhenAnotherDownloadRuns();
    void modelAdapterStartsDefaultModel_data();
    void modelAdapterStartsDefaultModel();
    void modelAdapterRefreshesMirrorBeforeEachStart();
    void modelAdapterRejectsEmptyDependencies();
    void modelAdapterFiltersCoordinatorSignals();
    void modelAdapterObservationIsIdempotentAndSwitchable();
    void externalDownloadDoesNotBlockOnboarding();
    void cancelWithModelIdOnlyAffectsThatModel();
    void cancelAfterStartResetsToPending();
    void cancelExternalDownloadByModelId();
    void cancelHidesDownloadEntry();
    void cancelExternalDownloadPreservesOnboardingState();
    void modelAdapterForwardsDownloadingAndIdleState();
    void externalDownloadProgressRefreshesUI();
    void progressDoesNotEmitViewStateChanged();
    void modelProgressChangedCarriesModelId();
    void externalDownloadSuccessRefreshesUI();
    void externalDownloadFailureRefreshesUI();
    void downloadDoesNotChangeSelection();
    void downloadAutoSelectsWhenNoSelectedModel();
};

static void finishSuccessfulCommands(FakeCommandRunner &runner)
{
    runner.finish(QStringLiteral("service-after-model"), true);
    runner.finish(QStringLiteral("fcitx"), true);
    runner.finish(QStringLiteral("service-check"), true);
}

static void finishInitialNotReady(FakeCommandRunner &runner)
{
    runner.finish(QStringLiteral("service-initial-check"), false,
                  QStringLiteral("inactive"));
    runner.calls.clear();
}

void TestOnboardingSetupController::allSuccessWritesCompletion()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    QSignalSpy completeSpy(&controller, &OnboardingSetupController::setupComplete);

    finishInitialNotReady(runner);
    controller.start();
    model.finish(true);
    finishSuccessfulCommands(runner);

    QVERIFY(controller.isComplete());
    QVERIFY(state.isComplete());
    QCOMPARE(completeSpy.count(), 1);
}

void TestOnboardingSetupController::modelSelectionIsLockedWhileSetupUsesTheModel()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);

    QVERIFY(controller.setSelectedModelId(QStringLiteral("qwen3-asr-1.7b")));
    QCOMPARE(controller.selectedModelId(), QStringLiteral("qwen3-asr-1.7b"));
    controller.start();
    QVERIFY(!controller.setSelectedModelId(QStringLiteral("qwen3-asr-0.6b")));
    QCOMPARE(controller.selectedModelId(), QStringLiteral("qwen3-asr-1.7b"));
}

void TestOnboardingSetupController::partialFailureDoesNotComplete()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);

    finishInitialNotReady(runner);
    controller.start();
    model.finish(true);
    runner.finish(QStringLiteral("service-after-model"), true);
    runner.finish(QStringLiteral("fcitx"), false,
                  QStringLiteral("fcitx5 exited with status 1"));
    runner.finish(QStringLiteral("service-check"), true);

    QVERIFY(!controller.isComplete());
    QVERIFY(!state.isComplete());
    QCOMPARE(controller.itemState(SetupItem::Fcitx), SetupItemState::Failed);
    QCOMPARE(controller.itemError(SetupItem::Fcitx),
             QStringLiteral("fcitx5 exited with status 1"));
}

void TestOnboardingSetupController::retryRunsOnlyFailedItems()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);
    controller.start();
    model.finish(true);
    runner.finish(QStringLiteral("service-after-model"), true);
    runner.finish(QStringLiteral("fcitx"), false, QStringLiteral("failed"));
    runner.finish(QStringLiteral("service-check"), true);
    QCOMPARE(runner.calls.size(), 3);
    controller.retryFailed();
    QCOMPARE(runner.calls.size(), 4);
    QCOMPARE(runner.calls.last().id, QStringLiteral("fcitx"));
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Succeeded);
    QCOMPARE(model.starts, 1);
}

void TestOnboardingSetupController::duplicateStartIsIgnoredWhileRunning()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);

    finishInitialNotReady(runner);
    controller.start();
    controller.start();

    QCOMPARE(model.starts, 1);
    QCOMPARE(runner.calls.size(), 1);
    QVERIFY(controller.isRunning());
    QVERIFY(controller.hasStarted());
}

void TestOnboardingSetupController::reconstructsPresentAndRunningModel()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource presentModel;
    presentModel.present = true;
    FakeCommandRunner firstRunner;
    OnboardingSetupController first(&presentModel, &firstRunner, &state);
    QCOMPARE(first.itemState(SetupItem::Model), SetupItemState::Succeeded);
    QCOMPARE(presentModel.starts, 0);
    QVERIFY(!first.hasStarted());

    FakeModelSource runningModel;
    runningModel.running = true;
    FakeCommandRunner secondRunner;
    OnboardingSetupController second(&runningModel, &secondRunner, &state);
    QCOMPARE(second.itemState(SetupItem::Model), SetupItemState::Running);
    QCOMPARE(runningModel.starts, 0);
    QVERIFY(!second.hasStarted());
}

void TestOnboardingSetupController::completedStateStartsReadyWithoutWork()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    QVERIFY(state.markComplete());
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);

    QVERIFY(controller.isComplete());
    QVERIFY(runner.calls.isEmpty());
    for (SetupItem item : {SetupItem::Model, SetupItem::UiAutostart,
                           SetupItem::Service, SetupItem::Fcitx}) {
        QCOMPARE(controller.itemState(item), SetupItemState::Succeeded);
    }

    controller.start();
    QCOMPARE(model.starts, 0);
    QVERIFY(runner.calls.isEmpty());
}

void TestOnboardingSetupController::finishRestartsFcitxAndWaitsForSuccess()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    QVERIFY(state.markComplete());
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    QSignalSpy readySpy(&controller, &OnboardingSetupController::readyToOpenSettings);

    controller.finishAndRestartFcitx();
    controller.finishAndRestartFcitx();
    QVERIFY(!controller.isComplete());
    QVERIFY(controller.isRunning());
    QCOMPARE(runner.calls.size(), 1);
    QCOMPARE(runner.calls.last().program, QStringLiteral("fcitx5"));
    QCOMPARE(runner.calls.last().arguments, QStringList({QStringLiteral("-rd")}));
    QCOMPARE(readySpy.count(), 0);

    runner.finish(QStringLiteral("fcitx"), false, QStringLiteral("restart failed"));
    QVERIFY(!controller.isComplete());
    QCOMPARE(controller.itemState(SetupItem::Fcitx), SetupItemState::Failed);
    QCOMPARE(readySpy.count(), 0);
    controller.retryFailed();
    QCOMPARE(runner.calls.size(), 2);
    runner.finish(QStringLiteral("fcitx"), true);
    QVERIFY(controller.isComplete());
    QCOMPARE(readySpy.count(), 1);
    QCOMPARE(model.starts, 0);
}

void TestOnboardingSetupController::reconstructionPreservesReadyItemsWithoutMutation()
{
QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    QCOMPARE(runner.calls.size(), 1);
    QCOMPARE(runner.calls.at(0).id, QStringLiteral("service-initial-check"));
    runner.finish(QStringLiteral("service-initial-check"), true);
    QCOMPARE(controller.itemState(SetupItem::UiAutostart), SetupItemState::Pending);
    QCOMPARE(controller.itemState(SetupItem::Service), SetupItemState::Succeeded);
    runner.calls.clear();
    controller.start();
    QCOMPARE(model.starts, 1);
    QCOMPARE(runner.calls.size(), 1);
    QCOMPARE(runner.calls.at(0).id, QStringLiteral("fcitx"));
}

void TestOnboardingSetupController::reconstructionLeavesNotReadyItemsPending()
{
QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    runner.finish(QStringLiteral("service-initial-check"), false, QStringLiteral("inactive"));
    QCOMPARE(controller.itemState(SetupItem::UiAutostart), SetupItemState::Pending);
    QCOMPARE(controller.itemState(SetupItem::Service), SetupItemState::Pending);
    QVERIFY(controller.itemError(SetupItem::UiAutostart).isEmpty());
    QVERIFY(controller.itemError(SetupItem::Service).isEmpty());
    QVERIFY(controller.aggregateError().isEmpty());
    QVERIFY(!controller.hasStarted());
}

void TestOnboardingSetupController::startRunsOnlyMissingReconstructedItems()
{
QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.present = true;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    runner.finish(QStringLiteral("service-initial-check"), false, QStringLiteral("inactive"));
    runner.calls.clear();
    controller.start();
    QCOMPARE(model.starts, 0);
    QCOMPARE(runner.calls.size(), 2);
    QCOMPARE(runner.calls.at(0).id, QStringLiteral("fcitx"));
    QCOMPARE(runner.calls.at(1).id, QStringLiteral("service"));
}

void TestOnboardingSetupController::startPreservesRunningModelAndLaunchesOtherItems()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.running = true;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);

    controller.start();

    QCOMPARE(model.starts, 0);
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);
    QCOMPARE(runner.calls.size(), 1);
    QCOMPARE(runner.calls.at(0).id, QStringLiteral("fcitx"));
}

void TestOnboardingSetupController::startDuringReconstructionIsQueued()
{
QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);

    controller.start();
    QVERIFY(controller.hasStarted());
    QCOMPARE(runner.calls.size(), 1);
    QCOMPARE(runner.calls.at(0).id, QStringLiteral("service-initial-check"));
    QCOMPARE(model.starts, 0);
    runner.finish(QStringLiteral("service-initial-check"), false,
                  QStringLiteral("inactive"));

    QCOMPARE(model.starts, 1);
    QCOMPARE(runner.calls.size(), 2);
    QCOMPARE(runner.calls.at(1).id, QStringLiteral("fcitx"));
}

void TestOnboardingSetupController::reconstructionTimeoutIsRecoverable()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.present = true;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    runner.finish(QStringLiteral("service-initial-check"), false,
                  QStringLiteral("systemctl failed to start"));

    QCOMPARE(controller.itemState(SetupItem::UiAutostart), SetupItemState::Pending);
    QCOMPARE(controller.itemState(SetupItem::Service), SetupItemState::Pending);
    QVERIFY(controller.itemError(SetupItem::UiAutostart).isEmpty());
    QVERIFY(controller.itemError(SetupItem::Service).isEmpty());
    runner.calls.clear();

    controller.start();

    QCOMPARE(runner.calls.size(), 2);
    QCOMPARE(runner.calls.at(0).id, QStringLiteral("fcitx"));
    QCOMPARE(runner.calls.at(1).id, QStringLiteral("service"));
    QCOMPARE(runner.calls.at(1).arguments,
             QStringList({QStringLiteral("--socket-only")}));
}

void TestOnboardingSetupController::canceledDownloadIsFailure()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);

    finishInitialNotReady(runner);
    controller.start();
    model.finish(false, QStringLiteral("Download canceled"));

    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Failed);
    QCOMPARE(controller.itemError(SetupItem::Model),
             QStringLiteral("Download canceled"));
}

void TestOnboardingSetupController::persistenceFailureIsAggregateFailure()
{
    QTemporaryDir dir;
    const QString blockingPath = dir.filePath(QStringLiteral("not-a-directory"));
    QFile file(blockingPath);
    QVERIFY(file.open(QIODevice::WriteOnly));
    file.close();
    OnboardingState state(blockingPath + QStringLiteral("/ui-state.ini"));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    QSignalSpy failedSpy(&controller, &OnboardingSetupController::setupFailed);
    QSignalSpy completeSpy(&controller, &OnboardingSetupController::setupComplete);

    finishInitialNotReady(runner);
    controller.start();
    model.finish(true);
    finishSuccessfulCommands(runner);

    QVERIFY(!controller.isComplete());
    QVERIFY(!controller.aggregateError().isEmpty());
    QVERIFY(controller.aggregateError().contains(QStringLiteral("onboarding"),
                                                  Qt::CaseInsensitive));
    QCOMPARE(failedSpy.count(), 1);
    QCOMPARE(completeSpy.count(), 0);
}

void TestOnboardingSetupController::commandsAndProbesAreExact()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);
    controller.start();
    QCOMPARE(controller.itemState(SetupItem::UiAutostart), SetupItemState::Succeeded);
    QCOMPARE(runner.calls.at(0).id, QStringLiteral("fcitx"));
    QCOMPARE(runner.calls.at(0).program, QStringLiteral("fcitx5"));
    QCOMPARE(runner.calls.at(0).arguments, QStringList({QStringLiteral("-rd")}));
    model.finish(true);
    QCOMPARE(runner.calls.size(), 2);
    QCOMPARE(runner.calls.at(1).id, QStringLiteral("service-after-model"));
    QVERIFY(runner.calls.at(1).program.endsWith(QStringLiteral("/deepin-echoflow-session-start")));
    QCOMPARE(runner.calls.at(1).arguments, QStringList({QStringLiteral("--socket-only")}));
    runner.finish(QStringLiteral("service-after-model"), true);
    QCOMPARE(controller.itemState(SetupItem::UiAutostart), SetupItemState::Succeeded);
    QCOMPARE(controller.itemState(SetupItem::Service), SetupItemState::Running);
    QCOMPARE(runner.calls.at(2).id, QStringLiteral("service-check"));
    QCOMPARE(runner.calls.at(2).arguments,
             QStringList({QStringLiteral("--user"), QStringLiteral("is-active"),
                          QStringLiteral("deepin-echoflow.socket")}));
    runner.finish(QStringLiteral("service-check"), true);
    QCOMPARE(controller.itemState(SetupItem::Service), SetupItemState::Succeeded);
}

void TestOnboardingSetupController::reportsModelProgress()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    QSignalSpy progressSpy(&controller, &OnboardingSetupController::progressChanged);
    finishInitialNotReady(runner);
    controller.start();

    model.reportProgress(12, 40);

    QCOMPARE(controller.progressDone(), 12);
    QCOMPARE(controller.progressTotal(), 40);
    QCOMPARE(progressSpy.count(), 1);
}

void TestOnboardingSetupController::processRunnerReportsSuccess()
{
    QProcessSetupCommandRunner runner;
    QSignalSpy spy(&runner, &SetupCommandRunner::finished);
    runner.run(QStringLiteral("success"), QStringLiteral("/bin/sh"),
               {QStringLiteral("-c"), QStringLiteral("exit 0")});
    QTRY_COMPARE_WITH_TIMEOUT(spy.count(), 1, 2000);
    QCOMPARE(spy.first().at(0).toString(), QStringLiteral("success"));
    QCOMPARE(spy.first().at(1).toBool(), true);
}

void TestOnboardingSetupController::processRunnerReportsNonzeroAndStderr()
{
    QProcessSetupCommandRunner runner;
    QSignalSpy spy(&runner, &SetupCommandRunner::finished);
    runner.run(QStringLiteral("failure"), QStringLiteral("/bin/sh"),
               {QStringLiteral("-c"), QStringLiteral("echo broken >&2; exit 7")});
    QTRY_COMPARE_WITH_TIMEOUT(spy.count(), 1, 2000);
    QCOMPARE(spy.first().at(1).toBool(), false);
    QVERIFY(spy.first().at(2).toString().contains(QStringLiteral("broken")));
}

void TestOnboardingSetupController::processRunnerReportsNonzeroAndStdout()
{
    QProcessSetupCommandRunner runner;
    QSignalSpy spy(&runner, &SetupCommandRunner::finished);
    runner.run(QStringLiteral("inactive"), QStringLiteral("/bin/sh"),
               {QStringLiteral("-c"), QStringLiteral("echo inactive; exit 3")});
    QTRY_COMPARE_WITH_TIMEOUT(spy.count(), 1, 2000);
    QCOMPARE(spy.first().at(1).toBool(), false);
    QVERIFY(spy.first().at(2).toString().contains(QStringLiteral("inactive")));
}

void TestOnboardingSetupController::processRunnerReportsFailedStart()
{
    QProcessSetupCommandRunner runner;
    QSignalSpy spy(&runner, &SetupCommandRunner::finished);
    runner.run(QStringLiteral("missing"),
               QStringLiteral("/definitely/not/an/deepin-echoflow-command"), {});
    QTRY_COMPARE_WITH_TIMEOUT(spy.count(), 1, 2000);
    QCOMPARE(spy.first().at(1).toBool(), false);
    QVERIFY(!spy.first().at(2).toString().isEmpty());
}

void TestOnboardingSetupController::processRunnerRejectsDuplicateId()
{
    QProcessSetupCommandRunner runner;
    QSignalSpy spy(&runner, &SetupCommandRunner::finished);
    runner.run(QStringLiteral("same"), QStringLiteral("/bin/sh"),
               {QStringLiteral("-c"), QStringLiteral("sleep 0.1")});
    runner.run(QStringLiteral("same"), QStringLiteral("/bin/sh"),
               {QStringLiteral("-c"), QStringLiteral("exit 0")});

    QTRY_COMPARE_WITH_TIMEOUT(spy.count(), 2, 2000);
    QCOMPARE(spy.at(0).at(0).toString(), QStringLiteral("same"));
    QCOMPARE(spy.at(0).at(1).toBool(), false);
    QVERIFY(spy.at(0).at(2).toString().contains(QStringLiteral("already running")));
    QCOMPARE(spy.at(1).at(1).toBool(), true);
}

void TestOnboardingSetupController::processRunnerTimesOutAndReusesId()
{
    QTest::failOnWarning(QRegularExpression(
        QStringLiteral("QProcess: Destroyed while process.*running")));
    QProcessSetupCommandRunner runner(50);
    QSignalSpy spy(&runner, &SetupCommandRunner::finished);
    QElapsedTimer elapsed;
    elapsed.start();

    runner.run(QStringLiteral("slow"), QStringLiteral("/bin/sh"),
               {QStringLiteral("-c"),
                QStringLiteral("trap '' TERM; sleep 5")});

    QTRY_COMPARE_WITH_TIMEOUT(spy.count(), 1, 1000);
    QVERIFY(elapsed.elapsed() < 1000);
    QCOMPARE(spy.first().at(0).toString(), QStringLiteral("slow"));
    QCOMPARE(spy.first().at(1).toBool(), false);
    QVERIFY(spy.first().at(2).toString().contains(
        QStringLiteral("timed out after 50 ms")));

    runner.run(QStringLiteral("slow"), QStringLiteral("/bin/sh"),
               {QStringLiteral("-c"), QStringLiteral("exit 0")});
    QTRY_COMPARE_WITH_TIMEOUT(spy.count(), 2, 1000);
    QCOMPARE(spy.at(1).at(1).toBool(), true);
    QTest::qWait(100);
    QCOMPARE(spy.count(), 2);
}

void TestOnboardingSetupController::modelAdapterDetectsPresentModel()
{
    QTemporaryDir dir;
    const QString modelDir = dir.filePath(QStringLiteral("qwen3-asr-0.6b"));
    QVERIFY(QDir().mkpath(modelDir));
    QFile modelFile(modelDir + QStringLiteral("/qwen3-asr-0.6b-q4_k.gguf"));
    QVERIFY(modelFile.open(QIODevice::WriteOnly));
    modelFile.close();

    ModelSetupAdapter adapter(dir.path(), QStringLiteral("official"),
                              [](const QString &) { return echoflow::DownloadSnapshot{}; },
                              [](const echoflow::ModelEntry &, const QString &,
                                 const QString &) {});

    QVERIFY(adapter.modelPresent());
}

void TestOnboardingSetupController::modelAdapterDetectsMissingModel()
{
    QTemporaryDir dir;
    ModelSetupAdapter adapter(dir.path(), QStringLiteral("official"),
                              [](const QString &) { return echoflow::DownloadSnapshot{}; },
                              [](const echoflow::ModelEntry &, const QString &,
                                 const QString &) {});

    QVERIFY(!adapter.modelPresent());
}

void TestOnboardingSetupController::modelAdapterMapsRetainedDownloadingSnapshot()
{
    QString requestedId;
    ModelSetupAdapter adapter(QStringLiteral("/unused"), QStringLiteral("official"),
                              [&requestedId](const QString &id) {
                                  requestedId = id;
                                  echoflow::DownloadSnapshot snapshot;
                                  snapshot.state = echoflow::DownloadState::Downloading;
                                  return snapshot;
                              },
                              [](const echoflow::ModelEntry &, const QString &,
                                 const QString &) {});

    QVERIFY(adapter.downloadRunning());
    QCOMPARE(requestedId, QStringLiteral("qwen3-asr-0.6b"));
}

void TestOnboardingSetupController::modelAdapterSelectsRequestedModelWhenAnotherDownloadRuns()
{
    bool downloading = true;
    ModelSetupAdapter adapter(QStringLiteral("/unused"), QStringLiteral("official"),
                              [&downloading](const QString &id) {
                                  echoflow::DownloadSnapshot snapshot;
                                  snapshot.state = downloading
                                          && id == QStringLiteral("qwen3-asr-0.6b")
                                      ? echoflow::DownloadState::Downloading
                                      : echoflow::DownloadState::Idle;
                                  return snapshot;
                              },
                              [](const echoflow::ModelEntry &, const QString &,
                                 const QString &) {});

    QVERIFY(adapter.setSelectedModelId(QStringLiteral("qwen3-asr-1.7b")));
    QCOMPARE(adapter.selectedModelId(), QStringLiteral("qwen3-asr-1.7b"));
    QVERIFY(!adapter.downloadRunning());
    downloading = false;
}

void TestOnboardingSetupController::modelAdapterStartsDefaultModel_data()
{
    QTest::addColumn<QString>("mirror");
    QTest::addColumn<QString>("expectedBaseUrl");

    QTest::newRow("official") << QStringLiteral("official")
                              << QStringLiteral("https://huggingface.co");
    QTest::newRow("hf-mirror") << QStringLiteral("hf-mirror")
                               << QStringLiteral("https://hf-mirror.com");
    QTest::newRow("default-empty") << QString()
                                   << QStringLiteral("https://hf-mirror.com");
}

void TestOnboardingSetupController::modelAdapterStartsDefaultModel()
{
    QFETCH(QString, mirror);
    QFETCH(QString, expectedBaseUrl);
    QTemporaryDir dir;
    int starts = 0;
    echoflow::ModelEntry startedEntry;
    QString startedDir;
    QString startedBaseUrl;
    ModelSetupAdapter adapter(
        dir.path(), mirror,
        [](const QString &) { return echoflow::DownloadSnapshot{}; },
        [&](const echoflow::ModelEntry &entry, const QString &targetDir,
            const QString &baseUrl) {
            ++starts;
            startedEntry = entry;
            startedDir = targetDir;
            startedBaseUrl = baseUrl;
        });

    adapter.startDownload();

    QCOMPARE(starts, 1);
    QCOMPARE(QString::fromStdString(startedEntry.id),
             QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(QString::fromStdString(startedEntry.repo),
             QStringLiteral("cstr/qwen3-asr-0.6b-GGUF"));
    QCOMPARE(QString::fromStdString(startedEntry.displayName),
             QStringLiteral("Qwen3-ASR-0.6B (Q4_K GGUF)"));
    QCOMPARE(startedEntry.files.size(), std::size_t(1));
    QCOMPARE(QString::fromStdString(startedEntry.files.front()),
             QStringLiteral("qwen3-asr-0.6b-q4_k.gguf"));
    QCOMPARE(startedDir, dir.filePath(QStringLiteral("qwen3-asr-0.6b")));
    QCOMPARE(startedBaseUrl, expectedBaseUrl);
}

void TestOnboardingSetupController::modelAdapterRefreshesMirrorBeforeEachStart()
{
    QString mirror = QStringLiteral("hf-mirror");
    QStringList baseUrls;
    ModelSetupAdapter adapter(
        QStringLiteral("/unused"), [&mirror] { return mirror; },
        [](const QString &) { return echoflow::DownloadSnapshot{}; },
        [&baseUrls](const echoflow::ModelEntry &, const QString &,
                    const QString &baseUrl) { baseUrls.append(baseUrl); });

    adapter.startDownload();
    mirror = QStringLiteral("official");
    adapter.startDownload();

    QCOMPARE(baseUrls,
             QStringList({QStringLiteral("https://hf-mirror.com"),
                          QStringLiteral("https://huggingface.co")}));
}

void TestOnboardingSetupController::modelAdapterRejectsEmptyDependencies()
{
    const ModelSetupAdapter::MirrorProvider mirror =
        [] { return QStringLiteral("official"); };
    const ModelSetupAdapter::SnapshotProvider snapshot =
        [](const QString &) { return echoflow::DownloadSnapshot{}; };
    const ModelSetupAdapter::StartDownload start =
        [](const echoflow::ModelEntry &, const QString &, const QString &) {};

    QVERIFY_EXCEPTION_THROWN(
        ModelSetupAdapter(QStringLiteral("/unused"),
                          ModelSetupAdapter::MirrorProvider{}, snapshot, start),
        std::invalid_argument);
    QVERIFY_EXCEPTION_THROWN(
        ModelSetupAdapter(QStringLiteral("/unused"), mirror,
                          ModelSetupAdapter::SnapshotProvider{}, start),
        std::invalid_argument);
    QVERIFY_EXCEPTION_THROWN(
        ModelSetupAdapter(QStringLiteral("/unused"), mirror, snapshot,
                          ModelSetupAdapter::StartDownload{}),
        std::invalid_argument);
}

void TestOnboardingSetupController::modelAdapterFiltersCoordinatorSignals()
{
    ModelSetupAdapter adapter(QStringLiteral("/unused"), QStringLiteral("official"),
                              [](const QString &) { return echoflow::DownloadSnapshot{}; },
                              [](const echoflow::ModelEntry &, const QString &,
                                 const QString &) {});
    auto *coordinator = echoflow::ModelDownloadCoordinator::instance();
    adapter.observeCoordinator(coordinator);
    QSignalSpy progressSpy(&adapter, &ModelSetupSource::progress);
    QSignalSpy finishedSpy(&adapter, &ModelSetupSource::finished);

    // Adapter now forwards all model IDs — controller decides filtering.
    emit coordinator->progress(QStringLiteral("qwen3-asr-1.7b"), 1, 10,
                               QStringLiteral("other.gguf"));
    emit coordinator->stateChanged(QStringLiteral("qwen3-asr-1.7b"),
                                   echoflow::DownloadState::Failed,
                                   QStringLiteral("other failed"));
    emit coordinator->progress(QStringLiteral("qwen3-asr-0.6b"), 4, 10,
                               QStringLiteral("default.gguf"));
    emit coordinator->stateChanged(QStringLiteral("qwen3-asr-0.6b"),
                                   echoflow::DownloadState::Downloading, {});
    emit coordinator->stateChanged(QStringLiteral("qwen3-asr-0.6b"),
                                   echoflow::DownloadState::Idle, {});
    emit coordinator->stateChanged(QStringLiteral("qwen3-asr-0.6b"),
                                   echoflow::DownloadState::Succeeded, {});
    emit coordinator->stateChanged(QStringLiteral("qwen3-asr-0.6b"),
                                   echoflow::DownloadState::Failed,
                                   QStringLiteral("network error"));

    QCOMPARE(progressSpy.count(), 2);
    QCOMPARE(progressSpy.at(0).at(0).toString(), QStringLiteral("qwen3-asr-1.7b"));
    QCOMPARE(progressSpy.at(0).at(1).toLongLong(), 1);
    QCOMPARE(progressSpy.at(0).at(2).toLongLong(), 10);
    QCOMPARE(progressSpy.at(1).at(0).toString(), QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(progressSpy.at(1).at(1).toLongLong(), 4);
    QCOMPARE(progressSpy.at(1).at(2).toLongLong(), 10);
    QCOMPARE(finishedSpy.count(), 3);
    QCOMPARE(finishedSpy.at(0).at(0).toString(), QStringLiteral("qwen3-asr-1.7b"));
    QCOMPARE(finishedSpy.at(0).at(1).toBool(), false);
    QCOMPARE(finishedSpy.at(0).at(2).toString(), QStringLiteral("other failed"));
    QCOMPARE(finishedSpy.at(1).at(0).toString(), QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(finishedSpy.at(1).at(1).toBool(), true);
    QVERIFY(finishedSpy.at(1).at(2).toString().isEmpty());
    QCOMPARE(finishedSpy.at(2).at(0).toString(), QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(finishedSpy.at(2).at(1).toBool(), false);
    QCOMPARE(finishedSpy.at(2).at(2).toString(), QStringLiteral("network error"));

    // Downloading and Idle states are forwarded via downloadStateChanged
    // so UI can show/hide the cancel button during pre-sizing phase.
    QSignalSpy stateChangedSpy(&adapter, &ModelSetupSource::downloadStateChanged);
    emit coordinator->stateChanged(QStringLiteral("qwen3-asr-0.6b"),
                                   echoflow::DownloadState::Downloading, {});
    QCOMPARE(stateChangedSpy.count(), 1);
    QCOMPARE(stateChangedSpy.at(0).at(0).toString(), QStringLiteral("qwen3-asr-0.6b"));

    emit coordinator->stateChanged(QStringLiteral("qwen3-asr-1.7b"),
                                   echoflow::DownloadState::Idle, {});
    QCOMPARE(stateChangedSpy.count(), 2);
    QCOMPARE(stateChangedSpy.at(1).at(0).toString(), QStringLiteral("qwen3-asr-1.7b"));
}

void TestOnboardingSetupController::modelAdapterObservationIsIdempotentAndSwitchable()
{
    ModelSetupAdapter adapter(QStringLiteral("/unused"), QStringLiteral("official"),
                              [](const QString &) { return echoflow::DownloadSnapshot{}; },
                              [](const echoflow::ModelEntry &, const QString &,
                                 const QString &) {});
    auto *coordinator = echoflow::ModelDownloadCoordinator::instance();
    QSignalSpy progressSpy(&adapter, &ModelSetupSource::progress);

    adapter.observeCoordinator(coordinator);
    adapter.observeCoordinator(coordinator);
    emit coordinator->progress(QStringLiteral("qwen3-asr-0.6b"), 1, 3, {});
    QCOMPARE(progressSpy.count(), 1);

    adapter.observeCoordinator(nullptr);
    emit coordinator->progress(QStringLiteral("qwen3-asr-0.6b"), 2, 3, {});
    QCOMPARE(progressSpy.count(), 1);

    adapter.observeCoordinator(coordinator);
    emit coordinator->progress(QStringLiteral("qwen3-asr-0.6b"), 3, 3, {});
    QCOMPARE(progressSpy.count(), 2);
}

void TestOnboardingSetupController::externalDownloadDoesNotBlockOnboarding()
{
    // Regression: when a different (non-selected) model is downloading,
    // beginReconstruction must not mark the Model item as Running,
    // and startItem(Model) must still start the selected model's download.
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.present = false;
    model.downloadingForId = QStringLiteral("qwen3-asr-1.7b"); // different model downloading
    model.selectedId = QStringLiteral("qwen3-asr-0.6b");
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    runner.finish(QStringLiteral("service-initial-check"), false,
                  QStringLiteral("inactive"));
    runner.calls.clear();

    // Model must NOT be Running — only the selected model's download counts
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Pending);

    // Starting setup should start downloading the selected model, not skip it
    controller.start();
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);
    QCOMPARE(model.starts, 1);

    // The selected model finishes — controller should transition to Succeeded
    model.downloadingForId.clear();
    model.finish(true);
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Succeeded);
}

void TestOnboardingSetupController::cancelWithModelIdOnlyAffectsThatModel()
{
    // Regression: cancelModelDownload cancels based on coordinator download
    // state, not on the controller's own Running state or downloadingModelId_.
    // Canceling a model that is not actually downloading is a no-op.
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.present = false;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);

    controller.beginModelDownload(QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);
    QCOMPARE(model.starts, 1);
    // Simulate per-model-ID tracking: only 0.6b is downloading
    model.downloadingForId = QStringLiteral("qwen3-asr-0.6b");

    // Cancel with a *different* model ID that is NOT downloading — no-op
    controller.cancelModelDownload(QStringLiteral("qwen3-asr-1.7b"));
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);
    QVERIFY(model.cancelledId.isEmpty());

    // Cancel with the correct model ID (which IS downloading) — resets to Pending
    controller.cancelModelDownload(QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Pending);
    QCOMPARE(model.cancelledId, QStringLiteral("qwen3-asr-0.6b"));
}

void TestOnboardingSetupController::cancelAfterStartResetsToPending()
{
    // Regression: after start() sets started_ = true and triggers model
    // download via startItem(Model), cancelModelDownload must still work.
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.present = false;
    model.selectedId = QStringLiteral("qwen3-asr-0.6b");
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);

    // start() sets started_ = true and launches pending items including model download
    controller.start();
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);
    QCOMPARE(model.starts, 1);

    // Cancel the model download — must reset to Pending even though started_ is true
    controller.cancelModelDownload(QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Pending);
}


void TestOnboardingSetupController::cancelExternalDownloadByModelId()
{
    // Regression (corr-4 req 5a): settings page starts download of an
    // unselected model; onboarding can cancel it by model ID even though
    // the controller's own SetupItem::Model is not Running.
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.present = false;
    model.selectedId = QStringLiteral("qwen3-asr-0.6b");
    model.downloadingForId = QStringLiteral("qwen3-asr-1.7b");
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);

    // Controller's own model is NOT Running
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Pending);

    // Cancel the external download by model ID — must call cancelDownloadFor
    controller.cancelModelDownload(QStringLiteral("qwen3-asr-1.7b"));
    QCOMPARE(model.cancelledId, QStringLiteral("qwen3-asr-1.7b"));
    // Controller's own model state unchanged
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Pending);
}

void TestOnboardingSetupController::cancelHidesDownloadEntry()
{
    // Regression (corr-4 req 5b): after cancel, downloadRunningFor returns
    // false and viewStateChanged is emitted so UI hides the cancel button.
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.present = false;
    model.downloadingForId = QStringLiteral("qwen3-asr-1.7b");
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);

    QVERIFY(model.downloadRunningFor(QStringLiteral("qwen3-asr-1.7b")));

    QSignalSpy viewSpy(&controller, &OnboardingSetupController::viewStateChanged);
    controller.cancelModelDownload(QStringLiteral("qwen3-asr-1.7b"));
    QVERIFY(viewSpy.count() >= 1);
    QVERIFY(!model.downloadRunningFor(QStringLiteral("qwen3-asr-1.7b")));
}

void TestOnboardingSetupController::cancelExternalDownloadPreservesOnboardingState()
{
    // Regression (corr-4 req 5c): canceling an external download does not
    // change the onboarding install state or other model states.
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.present = false;
    model.selectedId = QStringLiteral("qwen3-asr-0.6b");
    model.downloadingForId = QStringLiteral("qwen3-asr-1.7b");
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);
    runner.calls.clear();

    controller.start();
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);
    QCOMPARE(model.starts, 1);

    // Cancel the external (1.7b) download — must not affect onboarding's model
    controller.cancelModelDownload(QStringLiteral("qwen3-asr-1.7b"));
    QCOMPARE(model.cancelledId, QStringLiteral("qwen3-asr-1.7b"));
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);

    // The onboarding's own model (0.6b) download is still running and can finish
    model.finish(true);
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Succeeded);
}

void TestOnboardingSetupController::modelAdapterForwardsDownloadingAndIdleState()
{
    // Regression (corr-4 req 3+4): adapter must forward Downloading and Idle
    // states via downloadStateChanged so UI can show cancel button during
    // pre-sizing phase (before first progress signal) and hide it on cancel.
    ModelSetupAdapter adapter(QStringLiteral("/unused"), QStringLiteral("official"),
                              [](const QString &) { return echoflow::DownloadSnapshot{}; },
                              [](const echoflow::ModelEntry &, const QString &,
                                 const QString &) {});
    auto *coordinator = echoflow::ModelDownloadCoordinator::instance();
    adapter.observeCoordinator(coordinator);
    QSignalSpy stateSpy(&adapter, &ModelSetupSource::downloadStateChanged);

    // Downloading — must forward immediately, before any progress signal
    emit coordinator->stateChanged(QStringLiteral("qwen3-asr-1.7b"),
                                   echoflow::DownloadState::Downloading, {});
    QCOMPARE(stateSpy.count(), 1);
    QCOMPARE(stateSpy.at(0).at(0).toString(), QStringLiteral("qwen3-asr-1.7b"));

    // Idle (cancel) — must forward so UI hides cancel button
    emit coordinator->stateChanged(QStringLiteral("qwen3-asr-1.7b"),
                                   echoflow::DownloadState::Idle, {});
    QCOMPARE(stateSpy.count(), 2);
    QCOMPARE(stateSpy.at(1).at(0).toString(), QStringLiteral("qwen3-asr-1.7b"));
}

void TestOnboardingSetupController::externalDownloadProgressRefreshesUI()
{
    // Regression (corr-5 req 1+2+5a, updated corr-6): onboarding tracks 0.6B,
    // settings page starts 1.7B download; 1.7B progress must trigger
    // modelProgressChanged (not viewStateChanged) so the QML Repeater is not
    // rebuilt, without advancing onboarding install progress.
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.present = false;
    model.selectedId = QStringLiteral("qwen3-asr-0.6b");
    model.downloadingForId = QStringLiteral("qwen3-asr-1.7b");
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);

    // Start onboarding download for 0.6B
    controller.start();
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);
    QCOMPARE(controller.selectedModelId(), QStringLiteral("qwen3-asr-0.6b"));

    QSignalSpy viewSpy(&controller, &OnboardingSetupController::viewStateChanged);
    QSignalSpy progSpy(&controller, &OnboardingSetupController::progressChanged);
    QSignalSpy modelProgSpy(&controller,
        &OnboardingSetupController::modelProgressChanged);

    // External 1.7B progress — must trigger modelProgressChanged but NOT
    // viewStateChanged (no Repeater rebuild) and NOT progressChanged.
    model.reportProgressFor(QStringLiteral("qwen3-asr-1.7b"), 500, 1000);
    QCOMPARE(viewSpy.count(), 0);
    QCOMPARE(progSpy.count(), 0);
    QCOMPARE(modelProgSpy.count(), 1);
    QCOMPARE(modelProgSpy.at(0).at(0).toString(), QStringLiteral("qwen3-asr-1.7b"));
    QCOMPARE(modelProgSpy.at(0).at(1).toLongLong(), 500);
    QCOMPARE(modelProgSpy.at(0).at(2).toLongLong(), 1000);

    // Onboarding's own 0.6B progress — must trigger modelProgressChanged and
    // progressChanged, but still NOT viewStateChanged.
    model.reportProgress(100, 200);
    QCOMPARE(viewSpy.count(), 0);
    QVERIFY(progSpy.count() >= 1);
    QCOMPARE(controller.progressDone(), 100);
    QCOMPARE(controller.progressTotal(), 200);
    QCOMPARE(modelProgSpy.count(), 2);
    QCOMPARE(modelProgSpy.at(1).at(0).toString(), QStringLiteral("qwen3-asr-0.6b"));

    // Onboarding install item still Running, downloadingModelId_ still 0.6B
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);
}

void TestOnboardingSetupController::progressDoesNotEmitViewStateChanged()
{
    // Regression (corr-6 req 1+4): byte-level progress updates must not emit
    // viewStateChanged(), which would rebuild the models Repeater in QML.
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);
    controller.start();

    QSignalSpy viewSpy(&controller, &OnboardingSetupController::viewStateChanged);
    QSignalSpy modelProgSpy(&controller,
        &OnboardingSetupController::modelProgressChanged);

    // Multiple rapid progress updates
    for (int i = 1; i <= 50; ++i) {
        model.reportProgress(i, 100);
    }

    // viewStateChanged must never fire from progress updates
    QCOMPARE(viewSpy.count(), 0);
    // modelProgressChanged must fire for every update
    QCOMPARE(modelProgSpy.count(), 50);
    QCOMPARE(controller.progressDone(), 50);
    QCOMPARE(controller.progressTotal(), 100);
}

void TestOnboardingSetupController::modelProgressChangedCarriesModelId()
{
    // Regression (corr-6 req 2+4): modelProgressChanged carries the modelId
    // so QML delegates can filter and update only the matching row.  Progress
    // for a non-tracked model still emits the signal (for other delegates).
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.selectedId = QStringLiteral("qwen3-asr-0.6b");
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);
    controller.start();

    QSignalSpy modelProgSpy(&controller,
        &OnboardingSetupController::modelProgressChanged);

    // Progress for the onboarding-tracked model
    model.reportProgress(10, 20);
    QCOMPARE(modelProgSpy.count(), 1);
    QCOMPARE(modelProgSpy.at(0).at(0).toString(), QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(modelProgSpy.at(0).at(1).toLongLong(), 10);
    QCOMPARE(modelProgSpy.at(0).at(2).toLongLong(), 20);

    // Progress for a different model (e.g. started from settings page)
    model.reportProgressFor(QStringLiteral("qwen3-asr-1.7b"), 30, 40);
    QCOMPARE(modelProgSpy.count(), 2);
    QCOMPARE(modelProgSpy.at(1).at(0).toString(), QStringLiteral("qwen3-asr-1.7b"));
    QCOMPARE(modelProgSpy.at(1).at(1).toLongLong(), 30);
    QCOMPARE(modelProgSpy.at(1).at(2).toLongLong(), 40);

    // No viewStateChanged from either
    QSignalSpy viewSpy(&controller, &OnboardingSetupController::viewStateChanged);
    model.reportProgress(50, 100);
    model.reportProgressFor(QStringLiteral("qwen3-asr-1.7b"), 60, 100);
    QCOMPARE(viewSpy.count(), 0);
}

void TestOnboardingSetupController::externalDownloadSuccessRefreshesUI()
{
    // Regression (corr-5 req 3+5b): 1.7B succeeds, UI must refresh (model card
    // shows downloaded), but onboarding's 0.6B install item is unaffected.
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.present = false;
    model.selectedId = QStringLiteral("qwen3-asr-0.6b");
    model.downloadingForId = QStringLiteral("qwen3-asr-1.7b");
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);

    controller.start();
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);

    QSignalSpy viewSpy(&controller, &OnboardingSetupController::viewStateChanged);

    // External 1.7B succeeds — must trigger viewStateChanged
    model.finishFor(QStringLiteral("qwen3-asr-1.7b"), true);
    QVERIFY(viewSpy.count() >= 1);

    // Onboarding's own model state unchanged
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);
    // Onboarding's own model can still finish normally
    model.finish(true);
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Succeeded);
}

void TestOnboardingSetupController::externalDownloadFailureRefreshesUI()
{
    // Regression (corr-5 req 3+5b+5d): 1.7B fails, UI must refresh (model card
    // shows failure), but onboarding's 0.6B install item is unaffected.
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.present = false;
    model.selectedId = QStringLiteral("qwen3-asr-0.6b");
    model.downloadingForId = QStringLiteral("qwen3-asr-1.7b");
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);

    controller.start();
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);

    QSignalSpy viewSpy(&controller, &OnboardingSetupController::viewStateChanged);

    // External 1.7B fails — must trigger viewStateChanged
    model.finishFor(QStringLiteral("qwen3-asr-1.7b"), false,
                    QStringLiteral("network error"));
    QVERIFY(viewSpy.count() >= 1);

    // Onboarding's own model state unchanged — not failed, still running
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);
    // Onboarding's own model can still finish normally
    model.finish(true);
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Succeeded);
}


void TestOnboardingSetupController::downloadDoesNotChangeSelection()
{
    // Regression (corr-7): 0.6B already downloaded+selected, click download 1.7B.
    // Download launcher must be called, 0.6B selection must be preserved,
    // model row must show Running state, and the controller must not
    // short-circuit because of viewStateChanged reentry.
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.present = true;
    model.presentModels.insert(QStringLiteral("qwen3-asr-0.6b"));
    model.selectedId = QStringLiteral("qwen3-asr-0.6b");
    model.modelChoicesData = QVariantList{
        QVariantMap{
            {QStringLiteral("id"), QStringLiteral("qwen3-asr-0.6b")},
            {QStringLiteral("downloaded"), true},
            {QStringLiteral("selected"), true},
        },
        QVariantMap{
            {QStringLiteral("id"), QStringLiteral("qwen3-asr-1.7b")},
            {QStringLiteral("downloaded"), false},
            {QStringLiteral("selected"), false},
        },
    };
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);

    QSignalSpy autoSelectSpy(&controller, &OnboardingSetupController::modelAutoSelected);

    // beginModelDownload for 1.7B — must NOT change selectedId
    QVERIFY(controller.beginModelDownload(QStringLiteral("qwen3-asr-1.7b")));
    QCOMPARE(model.starts, 1);
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);
    QCOMPARE(model.selectedId, QStringLiteral("qwen3-asr-0.6b"));

    // Finish the 1.7B download — selection must stay on 0.6B
    model.finishFor(QStringLiteral("qwen3-asr-1.7b"), true);
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Succeeded);
    QCOMPARE(model.selectedId, QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(autoSelectSpy.count(), 0);
}

void TestOnboardingSetupController::downloadAutoSelectsWhenNoSelectedModel()
{
    // Regression (corr-7): no model is downloaded+selected yet.
    // After a successful download, the newly downloaded model should be
    // auto-selected.
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.present = false;
    model.selectedId = QStringLiteral("qwen3-asr-0.6b");
    model.modelChoicesData = QVariantList{
        QVariantMap{
            {QStringLiteral("id"), QStringLiteral("qwen3-asr-0.6b")},
            {QStringLiteral("downloaded"), false},
            {QStringLiteral("selected"), false},
        },
        QVariantMap{
            {QStringLiteral("id"), QStringLiteral("qwen3-asr-1.7b")},
            {QStringLiteral("downloaded"), false},
            {QStringLiteral("selected"), false},
        },
    };
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialNotReady(runner);

    QSignalSpy autoSelectSpy(&controller, &OnboardingSetupController::modelAutoSelected);

    QVERIFY(controller.beginModelDownload(QStringLiteral("qwen3-asr-1.7b")));
    QCOMPARE(model.starts, 1);
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);

    // After 1.7B download succeeds, it should be auto-selected
    // because no model was downloaded+selected before.
    model.finishFor(QStringLiteral("qwen3-asr-1.7b"), true);
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Succeeded);
    QCOMPARE(model.selectedId, QStringLiteral("qwen3-asr-1.7b"));
    QCOMPARE(autoSelectSpy.count(), 1);
    QCOMPARE(autoSelectSpy.takeFirst().at(0).toString(), QStringLiteral("qwen3-asr-1.7b"));
}

QTEST_GUILESS_MAIN(TestOnboardingSetupController)

#include "test_onboarding_setup_controller.moc"
