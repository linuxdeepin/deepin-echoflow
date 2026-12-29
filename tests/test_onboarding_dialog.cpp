// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "OnboardingDialog.h"
#include "OnboardingSetupController.h"
#include "OnboardingState.h"
#include "SetupCommandRunner.h"

#include <QFont>
#include <QImage>
#include <QQuickItem>
#include <QSignalSpy>
#include <QTemporaryDir>
#include <QVariantMap>
#include <QTest>

class FakeModelSource final : public ModelSetupSource {
    Q_OBJECT
public:
    bool present = false;
    bool running = false;
    int starts = 0;
    QString selectedId = QStringLiteral("qwen3-asr-0.6b");
    QStringList downloadedIds;
    bool showDownloadedChoice = true;

    bool modelPresent() const override { return present; }
    bool downloadRunning() const override { return running; }
    bool downloadRunningFor(const QString &modelId) const override { Q_UNUSED(modelId) return running; }
    void startDownload() override { ++starts; running = true; }
    QString selectedModelId() const override { return selectedId; }
    bool setSelectedModelId(const QString &id) override
    {
        selectedId = id;
        return true;
    }
    void cancelDownloadFor(const QString &modelId) override { Q_UNUSED(modelId) cancelDownload(); }
    QVariantList modelChoices() const override
    {
        QVariantMap small;
        small.insert(QStringLiteral("id"), QStringLiteral("qwen3-asr-0.6b"));
        small.insert(QStringLiteral("name"), QStringLiteral("Qwen3-ASR-0.6B"));
        small.insert(QStringLiteral("description"), QStringLiteral("About 600 MB"));
        small.insert(QStringLiteral("downloaded"), showDownloadedChoice
                     && (downloadedIds.isEmpty() || downloadedIds.contains(QStringLiteral("qwen3-asr-0.6b"))));
        small.insert(QStringLiteral("downloading"), running);
        small.insert(QStringLiteral("selected"), selectedId == QStringLiteral("qwen3-asr-0.6b"));
        small.insert(QStringLiteral("done"), running ? 30 * 1024 * 1024 : 0);
        small.insert(QStringLiteral("total"), running ? 638 * 1024 * 1024 : 0);
        small.insert(QStringLiteral("error"), QString());
        QVariantMap large = small;
        large.insert(QStringLiteral("id"), QStringLiteral("qwen3-asr-1.7b"));
        large.insert(QStringLiteral("name"), QStringLiteral("Qwen3-ASR-1.7B"));
        large.insert(QStringLiteral("downloaded"), showDownloadedChoice
                     && (downloadedIds.isEmpty() || downloadedIds.contains(QStringLiteral("qwen3-asr-1.7b"))));
        large.insert(QStringLiteral("selected"), selectedId == QStringLiteral("qwen3-asr-1.7b"));
        return {small, large};
    }
    void finish(bool ok, const QString &error = {})
    {
        running = false;
        present = ok;
        emit finished(selectedId, ok, error);
    }
};

class FakeCommandRunner final : public SetupCommandRunner {
    Q_OBJECT
public:
    struct Call { QString id; QString program; QStringList args; };
    QList<Call> calls;
    void run(const QString &id, const QString &program,
             const QStringList &args) override
    {
        calls.append({id, program, args});
    }
    void finish(const QString &id, bool ok, const QString &error = {})
    {
        emit finished(id, ok, error);
    }
};

class TestOnboardingDialog final : public QObject {
    Q_OBJECT
private slots:
    void loadsFourDesignBackgrounds();
    void usesCompactQmlWindowAndNavigatesPages();
    void modelSelectionCannotChangeDuringDownload();
    void selectsDownloadedModelWhenConfiguredModelIsUnavailable();
    void modelDownloadCanStartAndCancel();
    void modelCardStartsTheSelectedDownload();
    void modelPageCannotAdvanceWithoutDownloadedModel();
    void laterConfirmationExitsWithoutCompletingSetup();
    void shortcutConflictPreventsAdvancing();
    void shortcutSelectionUpdatesTheTryPageHint();
    void startingSetupUsesTheSelectedModel();
    void voiceTestRequestsStartAndStopCommands();
};

static void finishInitialProbe(FakeCommandRunner &runner)
{
    runner.finish(QStringLiteral("service-initial-check"), false,
                  QStringLiteral("inactive"));
    runner.calls.clear();
}

static QObject *qmlObject(OnboardingDialog &view, const char *name)
{
    return view.rootObject()->findChild<QObject *>(QString::fromLatin1(name));
}

void TestOnboardingDialog::loadsFourDesignBackgrounds()
{
    for (int index = 1; index <= 4; ++index) {
        const QString path = QStringLiteral(":/onboarding/design-step-%1.png").arg(index);
        const QImage image(path);
        QVERIFY2(!image.isNull(), qPrintable(path));
        QCOMPARE(image.size(), QSize(1600, 1200));
    }
}

void TestOnboardingDialog::usesCompactQmlWindowAndNavigatesPages()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialProbe(runner);

    OnboardingDialog view(&controller);
    QCOMPARE(view.status(), QQuickView::Ready);
    QCOMPARE(view.size(), QSize(800, 600));
    QVERIFY(view.rootObject());
    QCOMPARE(view.currentPage(), 0);
    QCOMPARE(qmlObject(view, "introHeading")->property("titleText").toString(),
             QStringLiteral("Voice input, instant text"));
    QVERIFY(!qmlObject(view, "featureDots"));
    QVERIFY(qmlObject(view, "pageIndicator"));
    QVERIFY(qmlObject(view, "minimizeButton"));
    QCOMPARE(qmlObject(view, "minimizeButton")->property("width").toInt(), 40);
    QCOMPARE(qmlObject(view, "closeButton")->property("width").toInt(), 40);
    QCOMPARE(qmlObject(view, "nextButton")->property("width").toInt(), 80);
    QCOMPARE(qmlObject(view, "nextButton")->property("height").toInt(), 30);
    auto *windowControls = qobject_cast<QQuickItem *>(qmlObject(view, "windowControls"));
    auto *pageIndicator = qobject_cast<QQuickItem *>(qmlObject(view, "pageIndicator"));
    auto *nextButton = qobject_cast<QQuickItem *>(qmlObject(view, "nextButton"));
    QVERIFY(windowControls);
    QVERIFY(pageIndicator);
    QVERIFY(nextButton);
    QObject *nextButtonBackground = nextButton->property("background").value<QObject *>();
    QVERIFY(nextButtonBackground);
    QVERIFY(nextButtonBackground->property("radius").toReal() > 0);
    const QPointF indicatorPosition = pageIndicator->mapToItem(view.rootObject(), QPointF(0, 0));
    const QPointF nextPosition = nextButton->mapToItem(view.rootObject(), QPointF(0, 0));
    QCOMPARE(qRound(windowControls->x()), 720);
    QCOMPARE(qRound(windowControls->y()), 0);
    QCOMPARE(qRound(windowControls->width()), 80);
    QCOMPARE(qRound(windowControls->height()), 40);
    QCOMPARE(qRound(indicatorPosition.x()), 40);
    QCOMPARE(qRound(indicatorPosition.y()), 501);
    QCOMPARE(qRound(nextPosition.x()), 700);
    QCOMPARE(qRound(nextPosition.y()), 550);
    auto *accentWord = qmlObject(view, "introAccentWord");
    QVERIFY(accentWord);
    QCOMPARE(accentWord->property("text").toString(), QStringLiteral("instant text"));
    const QColor activeColor = view.rootObject()->property("accent").value<QColor>();
    QVERIFY(activeColor.isValid());
    QCOMPARE(accentWord->property("color").value<QColor>(), activeColor);
    auto *introHeading = qobject_cast<QQuickItem *>(qmlObject(view, "introHeading"));
    auto *introDescription = qobject_cast<QQuickItem *>(qmlObject(view, "introDescriptionLabel"));
    QVERIFY(introHeading && introDescription);
    QCOMPARE(qRound(introHeading->mapToItem(view.rootObject(), QPointF(0, 0)).y()), 214);
    QCOMPARE(qRound(introDescription->mapToItem(view.rootObject(), QPointF(0, 0)).y()), 283);
    auto *nextButtonLabel = qmlObject(view, "nextButtonLabel");
    QVERIFY(nextButtonLabel);
    QCOMPARE(nextButtonLabel->property("color").value<QColor>(), activeColor);
    const QFont nextButtonFont = nextButtonLabel->property("font").value<QFont>();
    QVERIFY(nextButtonFont.pixelSize() > 0);
    QVERIFY(!nextButtonFont.bold());
    auto *stepLabel = qmlObject(view, "stepLabel");
    QVERIFY(stepLabel);
    QCOMPARE(stepLabel->property("text").toString(), QStringLiteral("Step 1/4"));

    for (int page = 1; page < 4; ++page) {
        QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
        QCOMPARE(view.currentPage(), page);
        if (page == 1) {
            auto *modelHeadingAccent = qmlObject(view, "modelHeadingAccent");
            auto *modelDescription = qmlObject(view, "modelDescription");
            auto *modelCards = qobject_cast<QQuickItem *>(qmlObject(view, "modelCards"));
            auto *modelLaterButton = qmlObject(view, "modelLaterButton");
            QVERIFY(modelHeadingAccent);
            QCOMPARE(modelHeadingAccent->property("text").toString(),
                     QStringLiteral("download a local model"));
            QCOMPARE(modelHeadingAccent->property("color").value<QColor>(), activeColor);
            QVERIFY(modelDescription);
            QVERIFY(modelCards);
            QTRY_COMPARE(qRound(modelCards->mapToItem(view.rootObject(), QPointF(0, 0)).y()), 243);
            QCOMPARE(modelCards->property("spacing").toInt(), 10);
            QVERIFY(modelLaterButton);
            QVERIFY(!modelLaterButton->property("visible").toBool());
        }
        if (page == 2) {
            auto *shortcutDescription = qobject_cast<QQuickItem *>(qmlObject(view, "shortcutDescriptionLabel"));
            auto *shortcutCard = qobject_cast<QQuickItem *>(qmlObject(view, "shortcutSelectorCard"));
            QVERIFY(shortcutDescription && shortcutCard);
            QCOMPARE(qRound(shortcutDescription->mapToItem(view.rootObject(), QPointF(0, 0)).y()), 205);
            QCOMPARE(qRound(shortcutCard->mapToItem(view.rootObject(), QPointF(0, 0)).y()), 243);
            QCOMPARE(qRound(shortcutCard->width()), 392);
            QCOMPARE(qRound(shortcutCard->height()), 50);
        }
        if (page == 3) {
            auto *heading = qobject_cast<QQuickItem *>(qmlObject(view, "tryHeading"));
            auto *headingAccent = qmlObject(view, "tryHeadingAccent");
            auto *description = qobject_cast<QQuickItem *>(qmlObject(view, "tryDescriptionLabel"));
            auto *testArea = qobject_cast<QQuickItem *>(qmlObject(view, "wzTestArea"));
            QVERIFY(heading && headingAccent);
            QCOMPARE(qRound(heading->mapToItem(view.rootObject(), QPointF(0, 0)).y()), 150);
            QCOMPARE(qRound(heading->height()), 49);
            QCOMPARE(headingAccent->property("text").toString(), QStringLiteral("voice input"));
            QCOMPARE(headingAccent->property("color").value<QColor>(), activeColor);
            QCOMPARE(headingAccent->property("font").value<QFont>().weight(), static_cast<int>(QFont::Medium));
            QVERIFY(description);
            QCOMPARE(qRound(description->mapToItem(view.rootObject(), QPointF(0, 0)).y()), 197);
            QCOMPARE(qRound(description->height()), 18);
            QVERIFY(testArea);
            QCOMPARE(testArea->property("font").value<QFont>().weight(), static_cast<int>(QFont::Medium));
            QCOMPARE(qRound(testArea->width()), 392);
            QCOMPARE(qRound(testArea->height()), 142);
            QCOMPARE(qRound(testArea->property("leftPadding").toReal()), 15);
            QCOMPARE(qRound(testArea->property("rightPadding").toReal()), 15);
            QCOMPARE(qRound(testArea->property("topPadding").toReal()), 13);
            QCOMPARE(qRound(testArea->property("bottomPadding").toReal()), 13);
            QCOMPARE(qRound(testArea->mapToItem(view.rootObject(), QPointF(0, 0)).x()), 40);
            QCOMPARE(qRound(testArea->mapToItem(view.rootObject(), QPointF(0, 0)).y()), 229);
            QVERIFY(!testArea->property("enabled").toBool());
            QVERIFY(!qmlObject(view, "tryStatusCard"));
            auto *backButton = qobject_cast<QQuickItem *>(qmlObject(view, "backButton"));
            auto *finishButton = qobject_cast<QQuickItem *>(qmlObject(view, "nextButton"));
            QVERIFY(backButton && finishButton);
            QVERIFY(backButton->property("visible").toBool());
            QCOMPARE(qRound(backButton->width()), 80);
            QVERIFY(finishButton->width() >= 164);
            QVERIFY(finishButton->width() <= 240);
            QCOMPARE(qRound(finishButton->height()), 30);
            QVERIFY(qmlObject(view, "nextButtonLabel"));
            const QPointF backPosition = backButton->mapToItem(view.rootObject(), QPointF(0, 0));
            const QPointF finishPosition = finishButton->mapToItem(view.rootObject(), QPointF(0, 0));
            QCOMPARE(qRound(backPosition.x()), 800 - 20 - qRound(finishButton->width()) - 10 - 80);
            QCOMPARE(qRound(backPosition.y()), 550);
            QCOMPARE(qRound(finishPosition.x()), 800 - 20 - qRound(finishButton->width()));
            QCOMPARE(qRound(finishPosition.y()), 550);
            QCOMPARE(finishButton->property("text").toString(),
                     QStringLiteral("Finish setup and start using"));
        }
        auto *background = qmlObject(view, "onboardingBackground");
        QVERIFY(background);
        QCOMPARE(background->property("source").toUrl().toString(),
                 QStringLiteral("qrc:/onboarding/design-step-%1.png").arg(page + 1));
    }
    view.showForReplay();
    QCOMPARE(view.currentPage(), 0);
    view.showForIncompleteSetup();
    QCOMPARE(view.currentPage(), 3);
}

void TestOnboardingDialog::modelSelectionCannotChangeDuringDownload()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.running = true;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialProbe(runner);
    OnboardingDialog view(&controller);
    QSignalSpy selectionSpy(&view, &OnboardingDialog::modelSelectionChanged);
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
    QCOMPARE(view.currentPage(), 1);

    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "selectModel",
                                      Q_ARG(QVariant, QVariant(QStringLiteral("qwen3-asr-1.7b")))));
    QCOMPARE(controller.selectedModelId(), QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(selectionSpy.count(), 0);
}

void TestOnboardingDialog::selectsDownloadedModelWhenConfiguredModelIsUnavailable()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.selectedId = QStringLiteral("qwen3-asr-1.7b");
    model.downloadedIds = {QStringLiteral("qwen3-asr-0.6b")};
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialProbe(runner);
    OnboardingDialog view(&controller);
    QSignalSpy selectionSpy(&view, &OnboardingDialog::modelSelectionChanged);

    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
    QCOMPARE(view.currentPage(), 1);
    QTRY_COMPARE(controller.selectedModelId(), QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(selectionSpy.count(), 1);
    QVERIFY(controller.modelChoices().at(0).toMap().value(QStringLiteral("selected")).toBool());
}

void TestOnboardingDialog::modelDownloadCanStartAndCancel()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialProbe(runner);

    QVERIFY(controller.beginModelDownload(QStringLiteral("qwen3-asr-0.6b")));
    QCOMPARE(model.starts, 1);
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);
    controller.cancelModelDownload(QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Pending);
    QVERIFY(!controller.isComplete());
}

void TestOnboardingDialog::modelCardStartsTheSelectedDownload()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialProbe(runner);
    OnboardingDialog view(&controller);
    QSignalSpy selectionSpy(&view, &OnboardingDialog::modelSelectionChanged);
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "startModelDownload",
                                      Q_ARG(QVariant, QVariant(QStringLiteral("qwen3-asr-1.7b")))));
    QCOMPARE(model.starts, 1);
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);
    QCOMPARE(model.selectedId, QStringLiteral("qwen3-asr-0.6b"));
    QCOMPARE(selectionSpy.count(), 0);
}

void TestOnboardingDialog::modelPageCannotAdvanceWithoutDownloadedModel()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.showDownloadedChoice = false;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialProbe(runner);
    OnboardingDialog view(&controller);
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
    QCOMPARE(view.currentPage(), 1);
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
    QCOMPARE(view.currentPage(), 1);
}

void TestOnboardingDialog::laterConfirmationExitsWithoutCompletingSetup()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    model.showDownloadedChoice = false;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialProbe(runner);
    OnboardingDialog view(&controller);
    view.showForReplay();
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
    QCOMPARE(view.currentPage(), 1);
    auto *modelLaterButton = qmlObject(view, "modelLaterButton");
    auto *modelLaterButtonLabel = qmlObject(view, "modelLaterButtonLabel");
    QVERIFY(modelLaterButton);
    QVERIFY(modelLaterButton->property("visible").toBool());
    QVERIFY(modelLaterButtonLabel);
    const qreal laterLabelWidth = modelLaterButtonLabel->property("implicitWidth").toReal();
    const qreal laterButtonWidth = modelLaterButton->property("width").toReal();
    QVERIFY(laterButtonWidth > 48);
    QVERIFY(laterButtonWidth <= 160);
    QVERIFY(laterLabelWidth <= laterButtonWidth);
    QCOMPARE(modelLaterButtonLabel->property("color").value<QColor>(),
             view.rootObject()->property("ink").value<QColor>());
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "showLaterDialog"));
    auto *laterDialog = qmlObject(view, "laterDialog");
    QVERIFY(laterDialog);
    QTRY_VERIFY(laterDialog->property("visible").toBool());
    QCOMPARE(laterDialog->property("width").toInt(), 416);
    QCOMPARE(laterDialog->property("height").toInt(), 164);
    auto *dialogMessage = qmlObject(view, "laterDialogMessage");
    auto *dialogButtons = qmlObject(view, "laterDialogButtons");
    auto *exitButton = qmlObject(view, "exitLaterButton");
    auto *downloadButton = qmlObject(view, "stayDownloadButton");
    auto *appIcon = qmlObject(view, "laterDialogAppIcon");
    auto *dialogButtonsItem = qobject_cast<QQuickItem *>(dialogButtons);
    auto *exitButtonItem = qobject_cast<QQuickItem *>(exitButton);
    auto *downloadButtonItem = qobject_cast<QQuickItem *>(downloadButton);
    QVERIFY(dialogMessage && dialogButtonsItem && exitButtonItem && downloadButtonItem && appIcon);
    QTest::qWait(100);
    const auto buttonsTopLeft = dialogButtonsItem->mapToItem(nullptr, QPointF(0, 0));
    QCOMPARE(buttonsTopLeft.x(), 6.0);
    QCOMPARE(laterDialog->property("width").toReal() - buttonsTopLeft.x()
                 - dialogButtonsItem->width(), 6.0);
    QCOMPARE(laterDialog->property("height").toReal() - buttonsTopLeft.y()
                 - dialogButtonsItem->height(), 6.0);
    const auto exitTopLeft = exitButtonItem->mapToItem(nullptr, QPointF(0, 0));
    const auto downloadTopLeft = downloadButtonItem->mapToItem(nullptr, QPointF(0, 0));
    QCOMPARE(downloadTopLeft.x() - exitTopLeft.x() - exitButtonItem->width(), 6.0);
    QCOMPARE(dialogMessage->property("text").toString(),
             QStringLiteral("A model is required for speech input."));
    QCOMPARE(exitButton->property("text").toString(), QStringLiteral("Exit"));
    QCOMPARE(downloadButton->property("text").toString(), QStringLiteral("Go to download"));
    QCOMPARE(qRound(appIcon->property("width").toReal()), 20);
    QCOMPARE(qRound(appIcon->property("height").toReal()), 20);
    QVERIFY(!qmlObject(view, "laterDialogCloseButton"));
    QVERIFY(QMetaObject::invokeMethod(&view, "dismissForLater"));
    QVERIFY(!state.isComplete());
    QVERIFY(!controller.hasStarted());
}

void TestOnboardingDialog::shortcutConflictPreventsAdvancing()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialProbe(runner);
    OnboardingDialog view(&controller);
    view.setHandsFreeShortcut(QStringLiteral("right_ctrl"));
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
    QCOMPARE(view.currentPage(), 2);
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "selectShortcut",
                                      Q_ARG(QVariant, QVariant(QStringLiteral("right_ctrl")))));
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
    QCOMPARE(view.currentPage(), 2);
    QVERIFY(qmlObject(view, "shortcutConflict")->property("visible").toBool());
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "selectShortcut",
                                      Q_ARG(QVariant, QVariant(QStringLiteral("right_ctrl_alt")))));
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
    QCOMPARE(view.currentPage(), 3);
}

void TestOnboardingDialog::shortcutSelectionUpdatesTheTryPageHint()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialProbe(runner);
    OnboardingDialog view(&controller);
    view.setHandsFreeShortcut(QStringLiteral("none"));
    QSignalSpy shortcutSpy(&view, &OnboardingDialog::shortcutSelectionChanged);

    view.setInitialHoldShortcut(QStringLiteral("right_alt"));
    QCOMPARE(view.holdShortcutId(), QStringLiteral("right_alt"));
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
    QCOMPARE(qmlObject(view, "shortcutSelector")->property("currentText").toString(),
             QStringLiteral("Right Alt"));
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "selectShortcut",
                                      Q_ARG(QVariant, QVariant(QStringLiteral("right_ctrl")))));
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
    QCOMPARE(view.holdShortcutId(), QStringLiteral("right_ctrl"));
    QCOMPARE(shortcutSpy.count(), 1);
    QCOMPARE(qmlObject(view, "shortcutSelector")->property("currentText").toString(),
             QStringLiteral("Right Ctrl"));
    QCOMPARE(qmlObject(view, "wzTestArea")->property("placeholderText").toString(),
             QStringLiteral("Hold Right Ctrl and try saying a sentence"));
}

void TestOnboardingDialog::voiceTestRequestsStartAndStopCommands()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialProbe(runner);
    OnboardingDialog view(&controller);
    QSignalSpy startSpy(&view, &OnboardingDialog::voiceTestStartRequested);
    QSignalSpy stopSpy(&view, &OnboardingDialog::voiceTestStopRequested);

    view.startVoiceTest();
    view.stopVoiceTest();
    QCOMPARE(startSpy.count(), 1);
    QCOMPARE(stopSpy.count(), 1);
}

void TestOnboardingDialog::startingSetupUsesTheSelectedModel()
{
    QTemporaryDir dir;
    OnboardingState state(dir.filePath(QStringLiteral("ui-state.ini")));
    FakeModelSource model;
    FakeCommandRunner runner;
    OnboardingSetupController controller(&model, &runner, &state);
    finishInitialProbe(runner);
    QVERIFY(controller.setSelectedModelId(QStringLiteral("qwen3-asr-1.7b")));
    model.showDownloadedChoice = true;
    OnboardingDialog view(&controller);
    view.showForIncompleteSetup();
    for (int page = 0; page < 3; ++page)
        QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
    QVERIFY(QMetaObject::invokeMethod(view.rootObject(), "nextPage"));
    QCOMPARE(model.starts, 1);
    QCOMPARE(controller.itemState(SetupItem::Model), SetupItemState::Running);
}

QTEST_MAIN(TestOnboardingDialog)
#include "test_onboarding_dialog.moc"
