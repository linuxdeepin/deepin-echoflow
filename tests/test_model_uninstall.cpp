// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "EchoFlowSettings.h"
#include "ModelRowWidget.h"
#include "ModelUseLock.h"
#include "SettingsDialog.h"
#include "SettingsViewModel.h"
#include "ShortcutCaptureRequest.h"

#include <DDialog>
#include <DIconTheme>
#include <DGuiApplicationHelper>
#include <DSettings>
#include <DSettingsOption>
#include <QApplication>
#include <QDBusAbstractAdaptor>
#include <QDBusMetaType>
#include <QDBusConnection>
#include <QDBusInterface>
#include <QDBusObjectPath>
#include <QProcess>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QColor>
#include <QCursor>
#include <QScreen>
#include <QSet>
#include <QScopeGuard>
#include <QDir>
#include <QFile>
#include <QLabel>
#include <QPushButton>
#include <QSettings>
#include <QTemporaryDir>
#include <QQuickView>
#include <QQmlComponent>
#include <QQmlEngine>
#include <QQuickItem>
#include <QQuickItem>
#include <QTimer>
#include <QToolButton>
#include <QtTest>

#include <algorithm>
#include <fstream>
#include <csignal>
#include <unistd.h>
#include <limits>
#include <memory>
#include <functional>

using namespace echoflow;

struct FakeActivePort {
    QString name;
    QString description;
    uchar availability = 0;
};
Q_DECLARE_METATYPE(FakeActivePort)

QDBusArgument &operator<<(QDBusArgument &argument, const FakeActivePort &port) {
    argument.beginStructure();
    argument << port.name << port.description << port.availability;
    argument.endStructure();
    return argument;
}

const QDBusArgument &operator>>(const QDBusArgument &argument, FakeActivePort &port) {
    argument.beginStructure();
    argument >> port.name >> port.description >> port.availability;
    argument.endStructure();
    return argument;
}

class FakeShortcutCaptureGuard : public ShortcutCaptureGuard {
public:
    explicit FakeShortcutCaptureGuard(QObject *parent) : ShortcutCaptureGuard(parent) {}
    StartResult result = StartResult::Active;
    int starts = 0;
    int stops = 0;
    StartResult start(QWindow *) override { ++starts; return result; }
    void stop() override { ++stops; }
    void confirm() { emit activated(); }
    void interrupt() { emit lost(); }
};

static FakeShortcutCaptureGuard *useFakeShortcutGuard(SettingsViewModel *viewModel) {
    auto *guard = new FakeShortcutCaptureGuard(viewModel);
    viewModel->setShortcutCaptureGuard(guard);
    return guard;
}

class FakeDdeAudioRootAdaptor final : public QDBusAbstractAdaptor {
    Q_OBJECT
    Q_CLASSINFO("D-Bus Interface", "org.deepin.dde.Audio1")
    Q_PROPERTY(QString CardsWithoutUnavailable READ cardsWithoutUnavailable)
    Q_PROPERTY(QList<QDBusObjectPath> Sources READ sources)
public:
    explicit FakeDdeAudioRootAdaptor(QObject *parent) : QDBusAbstractAdaptor(parent) {}
    bool inputPresent = true;
    QString cardsWithoutUnavailable() const {
        if (!inputPresent) return QStringLiteral("[]");
        return QStringLiteral(R"([{"Id":10,"Name":"Test Card","Ports":[{"Name":"mic","Enabled":true,"Description":"Fallback Mic","Direction":2}]}])");
    }
    QList<QDBusObjectPath> sources() const {
        QList<QDBusObjectPath> result;
        if (inputPresent) result.push_back(QDBusObjectPath(QStringLiteral("/org/deepin/dde/Audio1/Source10")));
        result.push_back(QDBusObjectPath(QStringLiteral("/org/deepin/dde/Audio1/SourceVirtual")));
        return result;
    }
};

class FakeDdeAudioSourceAdaptor final : public QDBusAbstractAdaptor {
    Q_OBJECT
    Q_CLASSINFO("D-Bus Interface", "org.deepin.dde.Audio1.Source")
    Q_PROPERTY(uint Card READ card CONSTANT)
    Q_PROPERTY(QString Name READ name CONSTANT)
    Q_PROPERTY(FakeActivePort ActivePort READ activePort CONSTANT)
public:
    FakeDdeAudioSourceAdaptor(QObject *parent, uint card, QString name)
        : QDBusAbstractAdaptor(parent), card_(card), name_(std::move(name)) {}
    uint card() const { return card_; }
    QString name() const { return name_; }
    FakeActivePort activePort() const {
        return {QStringLiteral("mic-active"), QStringLiteral("Active Mic"), uchar(0)};
    }
private:
    uint card_;
    QString name_;
};

class FakeDdeAudioService final : public QObject {
public:
    static QString serviceName() { return QStringLiteral("org.deepin.echoflow.TestAudio"); }
    FakeDdeAudioService() {
        qDBusRegisterMetaType<FakeActivePort>();
        new FakeDdeAudioRootAdaptor(this);
        auto *physical = new QObject(this);
        new FakeDdeAudioSourceAdaptor(physical, 10, QStringLiteral("test.physical-mic"));
        auto *virtualSource = new QObject(this);
        new FakeDdeAudioSourceAdaptor(virtualSource, std::numeric_limits<uint>::max(),
                                      QStringLiteral("test.virtual-source"));
        auto bus = QDBusConnection::sessionBus();
        ready_ = bus.registerService(serviceName())
            && bus.registerObject(QStringLiteral("/org/deepin/dde/Audio1"), this,
                                  QDBusConnection::ExportAdaptors)
            && bus.registerObject(QStringLiteral("/org/deepin/dde/Audio1/Source10"), physical,
                                  QDBusConnection::ExportAdaptors)
            && bus.registerObject(QStringLiteral("/org/deepin/dde/Audio1/SourceVirtual"), virtualSource,
                                  QDBusConnection::ExportAdaptors);
    }
    ~FakeDdeAudioService() override {
        if (ready_) {
            auto bus = QDBusConnection::sessionBus();
            bus.unregisterObject(QStringLiteral("/org/deepin/dde/Audio1/Source10"));
            bus.unregisterObject(QStringLiteral("/org/deepin/dde/Audio1/SourceVirtual"));
            bus.unregisterObject(QStringLiteral("/org/deepin/dde/Audio1"));
            bus.unregisterService(serviceName());
        }
    }
    bool ready() const { return ready_; }
    void setInputPresent(bool present) { rootAdaptor()->inputPresent = present; }
private:
    FakeDdeAudioRootAdaptor *rootAdaptor() const {
        return findChild<FakeDdeAudioRootAdaptor *>();
    }
    bool ready_ = false;
};

class TestModelUninstall : public QObject {
    Q_OBJECT

private slots:
    void initTestCase();
    void cleanupTestCase();
    void requestedSettingsDefaults();
    void recognitionLanguageChoices();
    void microphoneChoicesMatchDdeAudioSources();
    void downloadButtonKeepsItsLabel();
    void polishRequiresInstalledModel();
    void keyboardShortcutPickersAvoidConflicts();
    void shortcutCaptureLifecycle();
    void shortcutConflictActions();
    void systemShortcutConflicts();
    void shortcutCaptureGuardLifecycle();
    void shortcutCaptureGuardCleanup();
    void shortcutCaptureRejectsStaleResults();
    void settingsPagesMatchDesign();
    void polishSectionTitleAndHintAlign();
    void modelActionShowsErrors();
    void titleBarAndSidebarUseAlignedSplit();
    void settingsWindowInitiallyCentered();
    void settingsColorsFollowTheme();
    void downloadProgressRendersSmallValues();
    void qmlUninstallConfirmation();
    void uninstallSelectedModel_data();
    void uninstallSelectedModel();

private:
    QTemporaryDir configDirectory_;
    std::unique_ptr<FakeDdeAudioService> fakeAudioService_;
    qint64 dbusDaemonPid_ = -1;
    QByteArray originalAudioService_;
    QByteArray originalSessionBusAddress_;
};

void TestModelUninstall::initTestCase() {
    QVERIFY(configDirectory_.isValid());
    auto iconPaths = Dtk::Gui::DIconTheme::dciThemeSearchPaths();
    iconPaths.prepend(QStringLiteral(":/dsg"));
    Dtk::Gui::DIconTheme::setDciThemeSearchPaths(iconPaths);
    originalSessionBusAddress_ = qgetenv("DBUS_SESSION_BUS_ADDRESS");
    qunsetenv("DBUS_SESSION_BUS_ADDRESS");
    QProcess dbusLauncher;
    dbusLauncher.start(QStringLiteral("dbus-daemon"),
        {QStringLiteral("--session"), QStringLiteral("--fork"),
         QStringLiteral("--print-address=1"), QStringLiteral("--print-pid=1")});
    QVERIFY(dbusLauncher.waitForFinished(3000));
    QVERIFY(dbusLauncher.exitStatus() == QProcess::NormalExit && dbusLauncher.exitCode() == 0);
    const auto outputLines = dbusLauncher.readAllStandardOutput().split('\n');
    QVERIFY(outputLines.size() >= 2 && !outputLines[0].isEmpty());
    bool pidOk = false;
    dbusDaemonPid_ = outputLines[1].toLongLong(&pidOk);
    QVERIFY(pidOk && dbusDaemonPid_ > 1);
    qputenv("DBUS_SESSION_BUS_ADDRESS", outputLines[0]);
    originalAudioService_ = qgetenv("ECHOFLOW_DDE_AUDIO_SERVICE");
    qputenv("ECHOFLOW_DDE_AUDIO_SERVICE", FakeDdeAudioService::serviceName().toUtf8());
    fakeAudioService_ = std::make_unique<FakeDdeAudioService>();
    QVERIFY2(fakeAudioService_->ready(), "failed to register fake DDE Audio D-Bus service");
    QVERIFY(EchoFlowSettings::instance()->init(configDirectory_.filePath(QStringLiteral("config.ini"))));
}

void TestModelUninstall::cleanupTestCase() {
    fakeAudioService_.reset();
    if (originalAudioService_.isNull()) qunsetenv("ECHOFLOW_DDE_AUDIO_SERVICE");
    else qputenv("ECHOFLOW_DDE_AUDIO_SERVICE", originalAudioService_);
    QDBusConnection::sessionBus().disconnectFromBus(QStringLiteral("qt_default_session_bus"));
    if (dbusDaemonPid_ > 1) {
        kill(static_cast<pid_t>(dbusDaemonPid_), SIGTERM);
        for (int attempt = 0; attempt < 20 && kill(static_cast<pid_t>(dbusDaemonPid_), 0) == 0; ++attempt)
            QTest::qWait(25);
        dbusDaemonPid_ = -1;
    }
    if (originalSessionBusAddress_.isNull()) qunsetenv("DBUS_SESSION_BUS_ADDRESS");
    else qputenv("DBUS_SESSION_BUS_ADDRESS", originalSessionBusAddress_);
}

void TestModelUninstall::requestedSettingsDefaults() {
    auto *settings = EchoFlowSettings::instance()->dsettings();
    const auto mirror = settings->option(QStringLiteral("basic.model.mirror"));
    const auto focusHint = settings->option(QStringLiteral("basic.interaction.focus_hint"));
    QVERIFY(mirror && focusHint);
    QCOMPARE(mirror->value().toString(), QStringLiteral("hf-mirror"));
    QCOMPARE(focusHint->value().toBool(), false);

    const QSettings saved(configDirectory_.filePath(QStringLiteral("config.ini")), QSettings::IniFormat);
    QCOMPARE(saved.value(QStringLiteral("basic.model.mirror/value")).toString(), QStringLiteral("hf-mirror"));
    QVERIFY(saved.contains(QStringLiteral("basic.interaction.focus_hint/value")));
    QCOMPARE(saved.value(QStringLiteral("basic.interaction.focus_hint/value")).toBool(), false);
}

void TestModelUninstall::recognitionLanguageChoices() {
    auto *settings = EchoFlowSettings::instance()->dsettings();
    SettingsDialog dialog(settings, configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    auto *bridge = qobject_cast<SettingsViewModel *>(dialog.window()->property("settingsBridge").value<QObject *>());
    QVERIFY(bridge);
    const auto choices = bridge->choices(QStringLiteral("basic.recognition.language"));
    const QStringList expected{QString(), QStringLiteral("Chinese"), QStringLiteral("English"),
                               QStringLiteral("Spanish"), QStringLiteral("Portuguese"),
                               QStringLiteral("French"), QStringLiteral("Italian")};
    QCOMPARE(choices.size(), expected.size());
    for (qsizetype i = 0; i < choices.size(); ++i)
        QCOMPARE(choices.at(i).toMap().value(QStringLiteral("key")).toString(), expected.at(i));
    QCOMPARE(choices.first().toMap().value(QStringLiteral("label")).toString(), QStringLiteral("Follow system language"));
    QCOMPARE(settings->option(QStringLiteral("basic.recognition.language"))->value().toString(), QString());
}

void TestModelUninstall::microphoneChoicesMatchDdeAudioSources() {
    auto *settings = EchoFlowSettings::instance();
    auto option = settings->dsettings()->option(QStringLiteral("basic.recording.source"));
    QVERIFY(option);
    SettingsDialog dialog(settings->dsettings(), configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    auto *bridge = qobject_cast<SettingsViewModel *>(dialog.window()->property("settingsBridge").value<QObject *>());
    QVERIFY(bridge);
    QSignalSpy fallback(settings, &EchoFlowSettings::microphoneFallbackToSystem);

    QVERIFY(QMetaObject::invokeMethod(settings, "refreshAudioSources", Qt::DirectConnection));
    auto choices = bridge->choices(QStringLiteral("basic.recording.source"));
    QCOMPARE(choices.size(), 2);
    QCOMPARE(choices.first().toMap().value(QStringLiteral("label")).toString(), QStringLiteral("System microphone"));
    QCOMPARE(choices.at(1).toMap().value(QStringLiteral("key")).toString(), QStringLiteral("test.physical-mic"));
    QCOMPARE(choices.at(1).toMap().value(QStringLiteral("label")).toString(),
             QStringLiteral("Active Mic (Test Card)"));
    // A virtual source has no physical card/input port and must be excluded.
    QVERIFY(std::none_of(choices.cbegin(), choices.cend(), [](const QVariant &choice) {
        return choice.toMap().value(QStringLiteral("key")).toString()
            == QLatin1String("test.virtual-source");
    }));

    option->setValue(QStringLiteral("test.physical-mic"));
    fakeAudioService_->setInputPresent(false);
    QMetaObject::invokeMethod(settings, "audioPropertiesChanged", Qt::DirectConnection,
        Q_ARG(QString, QStringLiteral("org.deepin.dde.Audio1")),
        Q_ARG(QVariantMap, (QVariantMap{{QStringLiteral("CardsWithoutUnavailable"), QStringLiteral("[]")},
                                       {QStringLiteral("Sources"), QVariantList{}}})),
        Q_ARG(QStringList, QStringList{}));
    QTRY_COMPARE(option->value().toString(), QString());
    QCOMPARE(fallback.size(), 1);
    choices = bridge->choices(QStringLiteral("basic.recording.source"));
    QCOMPARE(choices.size(), 1);
    QCOMPARE(choices.first().toMap().value(QStringLiteral("label")).toString(),
             QStringLiteral("System microphone"));
}

void TestModelUninstall::downloadButtonKeepsItsLabel() {
    const ModelEntry entry{"test-model-download", "Test model", "test/model", {"model.gguf"}};
    ModelRowWidget row(&entry, configDirectory_.filePath(QStringLiteral("control.sock")));
    row.show();
    const auto buttons = row.findChildren<QPushButton*>(QString(), Qt::FindDirectChildrenOnly);
    const auto visibleButton = [&buttons]() -> QPushButton* {
        for (auto *button : buttons) {
            if (button->isVisible()) {
                return button;
            }
        }
        return nullptr;
    };
    auto *button = visibleButton();
    QVERIFY(button);
    QCOMPARE(button->text(), QStringLiteral("Download"));
    QVERIFY(button->isEnabled());
    auto *cancelButton = row.findChild<QToolButton*>();
    QVERIFY(cancelButton && cancelButton->isHidden());

    auto *coordinator = ModelDownloadCoordinator::instance();
    const auto directory = EchoFlowSettings::instance()->modelDirectory(entry);
    const auto path = QString::fromStdString(directory.string());
    const auto invalidMirror = QStringLiteral("unsupported-scheme://localhost");
    coordinator->start(entry, path, invalidMirror);
    QCOMPARE(visibleButton(), button);
    QCOMPARE(button->text(), QStringLiteral("Download"));
    QVERIFY(!button->isEnabled());
    QVERIFY(cancelButton->isVisible());
    QVERIFY(cancelButton->text().isEmpty());
    cancelButton->click();
    QVERIFY(cancelButton->isHidden());
    QVERIFY(button->isEnabled());
    coordinator->start(entry, path, invalidMirror);
    QTRY_VERIFY(button->isEnabled());
    QCOMPARE(visibleButton(), button);
    QCOMPARE(button->text(), QStringLiteral("Download"));
    const auto *status = row.findChild<QLabel*>();
    QVERIFY(status && !status->text().isEmpty());

    std::ofstream(directory / entry.files.front()).put('x');
    coordinator->start(entry, path, invalidMirror);
    QVERIFY(visibleButton());
    QCOMPARE(visibleButton()->text(), QStringLiteral("Uninstall"));
}

void TestModelUninstall::polishRequiresInstalledModel() {
    auto *settings = EchoFlowSettings::instance();
    const auto enabled = settings->dsettings()->option(QStringLiteral("basic.polish.enabled"));
    QVERIFY(enabled);
    enabled->setValue(true);
    settings->refreshModelNameItems();
    QVERIFY(!enabled->value().toBool());

    SettingsDialog dialog(settings->dsettings(), configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    QObject *polishSwitch = dialog.window()->findChild<QObject *>(QStringLiteral("polishEnabledSwitch"));
    QVERIFY(polishSwitch);
    QVERIFY(!polishSwitch->property("enabled").toBool());

    const auto &entry = polishModelCatalog().front();
    const auto directory = settings->modelDirectory(entry);
    std::filesystem::create_directories(directory);
    for (const auto &file : entry.files) std::ofstream(directory / file).put('x');
    ModelDownloadCoordinator::instance()->start(entry, QString::fromStdString(directory.string()), {});
    QTRY_VERIFY(polishSwitch->property("enabled").toBool());
    enabled->setValue(true);
    QTRY_VERIFY(polishSwitch->property("checked").toBool());
    enabled->setValue(false);
    QTRY_VERIFY(!polishSwitch->property("checked").toBool());

    for (const auto &file : entry.files) QVERIFY(std::filesystem::remove(directory / file));
    settings->refreshModelNameItems();
    QTRY_VERIFY(!polishSwitch->property("enabled").toBool());
    QVERIFY(!enabled->value().toBool());
}

void TestModelUninstall::keyboardShortcutPickersAvoidConflicts() {
    auto *settings = EchoFlowSettings::instance();
    SettingsDialog dialog(settings->dsettings(), configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    auto *bridge = qobject_cast<SettingsViewModel *>(dialog.window()->property("settingsBridge").value<QObject *>());
    QVERIFY(bridge);
    const auto contains = [](const QVariantList &items, const QString &key) {
        for (const QVariant &item : items) if (item.toMap().value(QStringLiteral("key")).toString() == key) return true;
        return false;
    };
    const auto ctrl = QStringLiteral("right_ctrl");
    const auto alt = QStringLiteral("right_alt");
    const auto none = QStringLiteral("none");
    QVERIFY(contains(bridge->choices(QStringLiteral("basic.interaction.keyboard_hold")), ctrl));
    QVERIFY(contains(bridge->choices(QStringLiteral("basic.interaction.keyboard_hands_free")), none));
    bridge->setValue(QStringLiteral("basic.interaction.keyboard_hold"), alt);
    QVERIFY(!contains(bridge->choices(QStringLiteral("basic.interaction.keyboard_hands_free")), alt));
    QVERIFY(contains(bridge->choices(QStringLiteral("basic.interaction.keyboard_hands_free")), ctrl));
    bridge->setValue(QStringLiteral("basic.interaction.keyboard_hands_free"), ctrl);
    QVERIFY(!contains(bridge->choices(QStringLiteral("basic.interaction.keyboard_hold")), ctrl));

    bridge->setValue(QStringLiteral("basic.interaction.keyboard_hold"), QStringLiteral("left_alt"));
    bridge->setValue(QStringLiteral("basic.interaction.keyboard_hold"), alt);

    const auto persisted = readVoiceShortcuts(settings->configPath().toStdString());
    QCOMPARE(persisted.hold, VoiceShortcut::RightAlt);
    QCOMPARE(persisted.handsFree, VoiceShortcut::RightCtrl);
    settings->dsettings()->reset();
    QCOMPARE(bridge->value(QStringLiteral("basic.interaction.keyboard_hold")).toString(), alt);
    QCOMPARE(bridge->value(QStringLiteral("basic.interaction.keyboard_hands_free")).toString(), none);
}


void TestModelUninstall::shortcutCaptureLifecycle() {
    auto *settings = EchoFlowSettings::instance();
    settings->dsettings()->reset();
    SettingsDialog dialog(settings->dsettings(), configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    auto *bridge = qobject_cast<SettingsViewModel *>(dialog.window()->property("settingsBridge").value<QObject *>());
    QVERIFY(bridge);
    useFakeShortcutGuard(bridge);
    auto *label = dialog.window()->findChild<QObject *>(QStringLiteral("keyboard_holdShortcutLabel"));
    QVERIFY(label);
    const QString hold = QStringLiteral("basic.interaction.keyboard_hold");
    const QString handsFree = QStringLiteral("basic.interaction.keyboard_hands_free");
    const QString request = configDirectory_.filePath(QStringLiteral("deepin-echoflow-shortcut-capture"));
    bridge->setSystemShortcutQuery([](const QString &, QObject *, SystemShortcutCallback done) {
        done({true, {}});
    });
    QSignalSpy finished(bridge, &SettingsViewModel::shortcutCaptureFinished);

    dialog.show();
    auto *capture = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_holdShortcutCapture"));
    auto *prompt = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_holdCapturePrompt"));
    QVERIFY(capture && prompt);
    QTRY_VERIFY(capture->isVisible() && capture->width() > 0);
    const QPoint position = capture->mapToScene(QPointF(capture->width() / 2, capture->height() / 2)).toPoint();
    QTest::mouseClick(dialog.window(), Qt::LeftButton, Qt::NoModifier, position);
    QTRY_VERIFY(prompt->isVisible());
    QTRY_VERIFY(QFile::exists(request));
    bridge->applyShortcutCapture(hold, QStringLiteral("left_alt"));
    QTRY_VERIFY(!prompt->isVisible());
    QTRY_COMPARE(dialog.window()->findChild<QObject *>(QStringLiteral("keyboard_holdShortcutLabel"))->property("text").toString(), QStringLiteral("Left Alt"));

    QVERIFY(bridge->beginShortcutCapture(hold));
    QVERIFY(QFile::exists(request));
    bridge->applyShortcutCapture(hold, QStringLiteral("left_ctrl"));
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("left_ctrl"));
    QTRY_COMPARE(dialog.window()->findChild<QObject *>(QStringLiteral("keyboard_holdShortcutLabel"))->property("text").toString(), QStringLiteral("Left Ctrl"));
    QVERIFY(!QFile::exists(request));

    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("left_ctrl"));
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    QCOMPARE(finished.last().at(1).toBool(), false);
    QVERIFY(!finished.last().at(2).toString().isEmpty());

    QVERIFY(bridge->beginShortcutCapture(hold));
    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(hold, QStringLiteral("right_alt"));
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("left_ctrl"));
    bridge->cancelShortcutCapture(handsFree);
    bridge->applyShortcutCapture(handsFree, QStringLiteral("right_alt"));
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    QVERIFY(!QFile::exists(request));

    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("combo_3_116"));
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("combo_3_116"));
    QCOMPARE(readVoiceShortcuts(settings->configPath().toStdString()).handsFree, makeVoiceShortcut(3, 't'));
    QVERIFY(bridge->beginShortcutCapture(hold));
    bridge->applyShortcutCapture(hold, QStringLiteral("right_ctrl"));
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("left_ctrl"));
    QVERIFY(!finished.last().at(1).toBool());

    QVERIFY(bridge->beginShortcutCapture(hold));
    bridge->applyShortcutCapture(hold, QStringLiteral("none"));
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("none"));
    QVERIFY(bridge->beginShortcutCapture(hold));
    bridge->applyShortcutCapture(hold, QStringLiteral("combo_144_65474"));
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("combo_144_65474"));
    QTRY_COMPARE(dialog.window()->findChild<QObject *>(QStringLiteral("keyboard_holdShortcutLabel"))->property("text").toString(),
                 QStringLiteral("Left Shift + Right Super + F5"));
    QCOMPARE(readVoiceShortcuts(settings->configPath().toStdString()).hold,
             makeVoiceShortcut(static_cast<unsigned>(VoiceShortcut::LeftShift)
                               | static_cast<unsigned>(VoiceShortcut::RightSuper), kFirstFunctionKey + 4));
    QVERIFY(bridge->beginShortcutCapture(hold));
    bridge->applyShortcutCapture(hold, QStringLiteral("combo_0_65470"));
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("combo_0_65470"));
    QTRY_COMPARE(dialog.window()->findChild<QObject *>(QStringLiteral("keyboard_holdShortcutLabel"))->property("text").toString(),
                 QStringLiteral("F1"));
    settings->dsettings()->reset();
}


void TestModelUninstall::shortcutConflictActions() {
    auto *settings = EchoFlowSettings::instance();
    settings->dsettings()->reset();
    SettingsDialog dialog(settings->dsettings(), configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    auto *bridge = qobject_cast<SettingsViewModel *>(dialog.window()->property("settingsBridge").value<QObject *>());
    QVERIFY(bridge);
    useFakeShortcutGuard(bridge);
    bridge->setSystemShortcutQuery([](const QString &, QObject *, SystemShortcutCallback done) {
        done({true, {}});
    });
    dialog.show();
    const QString hold = QStringLiteral("basic.interaction.keyboard_hold");
    const QString handsFree = QStringLiteral("basic.interaction.keyboard_hands_free");
    auto *background = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_hands_freeConflictBackground"));
    auto *message = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_hands_freeConflictMessage"));
    auto *label = dialog.window()->findChild<QObject *>(QStringLiteral("keyboard_hands_freeShortcutLabel"));
    auto *cancel = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_hands_freeConflictCancel"));
    auto *replace = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_hands_freeConflictReplace"));
    QVERIFY(background && message && label && cancel && replace);
    const auto click = [&dialog](QQuickItem *item) {
        const auto point = item->mapToScene(QPointF(item->width() / 2, item->height() / 2)).toPoint();
        QTest::mouseClick(dialog.window(), Qt::LeftButton, Qt::NoModifier, point);
    };

    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("right_alt"));
    QTRY_VERIFY(background->isVisible() && message->isVisible());
    QCOMPARE(label->property("text").toString(), QStringLiteral("Right Alt"));
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    click(cancel);
    QTRY_VERIFY(!message->isVisible());
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("right_alt"));
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));

    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("right_alt"));
    QTRY_VERIFY(message->isVisible());
    click(replace);
    QTRY_VERIFY(!message->isVisible());
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("none"));
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("right_alt"));

    settings->dsettings()->reset();
    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("right_alt"));
    bridge->setValue(hold, QStringLiteral("left_alt"));
    bridge->replaceShortcutConflict(handsFree);
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("left_alt"));
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("right_alt"));
    settings->dsettings()->reset();
}


void TestModelUninstall::systemShortcutConflicts() {
    auto *settings = EchoFlowSettings::instance();
    settings->dsettings()->reset();
    SettingsDialog dialog(settings->dsettings(), configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    auto *bridge = qobject_cast<SettingsViewModel *>(dialog.window()->property("settingsBridge").value<QObject *>());
    QVERIFY(bridge);
    useFakeShortcutGuard(bridge);
    dialog.show();
    QStringList queries;
    std::vector<SystemShortcutCallback> callbacks;
    bridge->setSystemShortcutQuery([&](const QString &accelerator, QObject *, SystemShortcutCallback callback) {
        queries << accelerator;
        callbacks.push_back(std::move(callback));
    });
    const auto resetQueries = [&] { queries.clear(); callbacks.clear(); };
    QSignalSpy finished(bridge, &SettingsViewModel::shortcutCaptureFinished);
    const QString hold = QStringLiteral("basic.interaction.keyboard_hold");
    const QString handsFree = QStringLiteral("basic.interaction.keyboard_hands_free");
    auto *prompt = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_hands_freeCapturePrompt"));
    auto *message = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_hands_freeConflictMessage"));
    auto *name = dialog.window()->findChild<QObject *>(QStringLiteral("keyboard_hands_freeConflictName"));
    auto *replace = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_hands_freeConflictReplace"));
    QVERIFY(prompt && message && name && replace);

    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("combo_12_97"));
    QCOMPARE(queries, QStringList{QStringLiteral("<Control><Alt>A")});
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    QTRY_VERIFY(prompt->isVisible());
    QCOMPARE(prompt->property("text").toString(), QStringLiteral("Checking system shortcuts..."));
    callbacks[0]({true, QStringLiteral("Screenshot")});
    QTRY_VERIFY(message->isVisible());
    QCOMPARE(name->property("text").toString(), QStringLiteral("[Screenshot]"));
    QVERIFY(!replace->isVisible());
    bridge->replaceShortcutConflict(handsFree);
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    bridge->cancelShortcutConflict(handsFree);
    QTRY_VERIFY(!message->isVisible());
    resetQueries();

    // The system reserves Super_L; capturing Super_R must still report it.
    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("right_super"));
    QCOMPARE(queries, (QStringList{QStringLiteral("Super_R"), QStringLiteral("Super_L")}));
    QCOMPARE(callbacks.size(), size_t(2));
    callbacks[0]({true, {}});
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    QVERIFY(prompt->isVisible());
    callbacks[1]({true, QStringLiteral("Launcher")});
    QTRY_VERIFY(message->isVisible());
    QCOMPARE(name->property("text").toString(), QStringLiteral("[Launcher]"));
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    bridge->cancelShortcutConflict(handsFree);
    resetQueries();

    // A successful check waits for both sides and retains the selected side.
    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("right_ctrl"));
    QCOMPARE(queries, (QStringList{QStringLiteral("Control_R"), QStringLiteral("Control_L")}));
    callbacks[1]({true, {}});
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    callbacks[0]({true, {}});
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("right_ctrl"));
    bridge->setValue(handsFree, QStringLiteral("none"));
    resetQueries();

    // If the service is absent, keep local conflict checks and permit the shortcut.
    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("left_super"));
    QCOMPARE(callbacks.size(), size_t(2));
    callbacks[0]({false, {}, true});
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    callbacks[1]({false, {}, true});
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("left_super"));
    QVERIFY(finished.last().at(1).toBool());
    QVERIFY(!finished.last().at(2).toString().isEmpty());
    bridge->setValue(handsFree, QStringLiteral("none"));
    resetQueries();

    // A conflict from another lookup still wins over an unavailable reply.
    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("right_super"));
    callbacks[0]({false, {}, true});
    callbacks[1]({true, QStringLiteral("Launcher")});
    QTRY_VERIFY(message->isVisible());
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    bridge->cancelShortcutConflict(handsFree);
    resetQueries();

    // A failed lookup cannot be overridden by a successful sibling lookup.
    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("left_super"));
    callbacks[0]({false, {}});
    callbacks[1]({true, {}});
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    QVERIFY(!finished.last().at(2).toString().isEmpty());
    resetQueries();

    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("left_super"));
    QCOMPARE(queries, (QStringList{QStringLiteral("Super_L"), QStringLiteral("Super_R")}));
    QVERIFY(bridge->beginShortcutCapture(hold));
    callbacks[0]({true, {}});
    callbacks[1]({true, QStringLiteral("Launcher")});
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    QVERIFY(!message->isVisible());
    bridge->cancelShortcutCapture(hold);
    resetQueries();

    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("combo_0_65470"));
    QCOMPARE(queries, QStringList{QStringLiteral("F1")});
    callbacks[0]({false, {}});
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    QVERIFY(!finished.last().at(2).toString().isEmpty());
    resetQueries();

    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("right_alt"));
    QTRY_VERIFY(message->isVisible());
    bridge->replaceShortcutConflict(handsFree);
    QCOMPARE(queries, (QStringList{QStringLiteral("Alt_R"), QStringLiteral("Alt_L")}));
    callbacks[0]({true, {}});
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("right_alt"));
    callbacks[1]({true, QStringLiteral("System action")});
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("right_alt"));
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    QCOMPARE(name->property("text").toString(), QStringLiteral("[System action]"));
    bridge->cancelShortcutConflict(handsFree);
    resetQueries();

    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("combo_12_97"));
    bridge->setValue(hold, QStringLiteral("left_ctrl"));
    callbacks[0]({true, {}});
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    QTRY_VERIFY(message->isVisible());
    QVERIFY(replace->isVisible());
    bridge->cancelShortcutConflict(handsFree);
    resetQueries();

    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("combo_3_116"));
    bridge->setValue(handsFree, QStringLiteral("left_alt"));
    callbacks[0]({true, {}});
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("left_alt"));
    QVERIFY(!finished.last().at(2).toString().isEmpty());
    settings->dsettings()->reset();
    resetQueries();
    QVERIFY(bridge->beginShortcutCapture(handsFree));
    bridge->applyShortcutCapture(handsFree, QStringLiteral("combo_12_46"));
    QCOMPARE(queries, (QStringList{QStringLiteral("<Control><Alt>period"), QStringLiteral("<Control><Alt>.")}));
    callbacks[0]({true, {}});
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    callbacks[1]({true, QStringLiteral("Shutdown")});
    QTRY_VERIFY(message->isVisible());
    QCOMPARE(name->property("text").toString(), QStringLiteral("[Shutdown]"));
    QCOMPARE(bridge->value(handsFree).toString(), QStringLiteral("none"));
    bridge->cancelShortcutConflict(handsFree);
    settings->dsettings()->reset();
}

void TestModelUninstall::shortcutCaptureGuardLifecycle() {
    auto *settings = EchoFlowSettings::instance();
    settings->dsettings()->reset();
    SettingsDialog dialog(settings->dsettings(), configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    auto *bridge = qobject_cast<SettingsViewModel *>(dialog.window()->property("settingsBridge").value<QObject *>());
    QVERIFY(bridge);
    auto *guard = useFakeShortcutGuard(bridge);
    bridge->setSystemShortcutQuery([](const QString &, QObject *, SystemShortcutCallback done) { done({true, {}}); });
    const QString hold = QStringLiteral("basic.interaction.keyboard_hold");
    const QString request = configDirectory_.filePath(QStringLiteral("deepin-echoflow-shortcut-capture"));
    QSignalSpy ready(bridge, &SettingsViewModel::shortcutCaptureReady);
    QSignalSpy finished(bridge, &SettingsViewModel::shortcutCaptureFinished);
    dialog.show();
    auto *capture = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_holdShortcutCapture"));
    auto *prompt = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_holdCapturePrompt"));
    QVERIFY(capture && prompt);
    QTRY_VERIFY(capture->isVisible() && capture->width() > 0);
    const auto point = capture->mapToScene(QPointF(capture->width() / 2, capture->height() / 2)).toPoint();

    guard->result = ShortcutCaptureGuard::StartResult::Pending;
    QTest::mouseClick(dialog.window(), Qt::LeftButton, Qt::NoModifier, point);
    QTRY_VERIFY(bridge->shortcutCapturePreparing(hold));
    QTRY_VERIFY(prompt->isVisible());
    QCOMPARE(prompt->property("text").toString(), QStringLiteral("Preparing keyboard capture..."));
    QVERIFY(!QFile::exists(request));
    bridge->applyShortcutCapture(hold, QStringLiteral("left_alt"));
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("right_alt"));
    guard->confirm();
    QVERIFY(!bridge->shortcutCapturePreparing(hold));
    QTRY_COMPARE(prompt->property("text").toString(), QStringLiteral("Please re-enter the shortcut"));
    QVERIFY(QFile::exists(request));
    QCOMPARE(ready.size(), 1);
    guard->interrupt();
    QVERIFY(!QFile::exists(request));
    QCOMPARE(guard->stops, 1);
    QVERIFY(!finished.last().at(2).toString().isEmpty());

    QVERIFY(bridge->beginShortcutCapture(hold));
    bridge->cancelShortcutCapture(hold);
    QCOMPARE(guard->stops, 2);
    guard->confirm();
    QVERIFY(!QFile::exists(request));
    QCOMPARE(ready.size(), 1);

    guard->result = ShortcutCaptureGuard::StartResult::Failed;
    QVERIFY(!bridge->beginShortcutCapture(hold));
    QVERIFY(!QFile::exists(request));
    QCOMPARE(guard->stops, 3);
    QVERIFY(!finished.last().at(2).toString().isEmpty());

    guard->result = ShortcutCaptureGuard::StartResult::Active;
    QVERIFY(bridge->beginShortcutCapture(hold));
    QVERIFY(QFile::exists(request));
    dialog.window()->hide();
    QVERIFY(!QFile::exists(request));
    QCOMPARE(guard->stops, 4);
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("right_alt"));

    QVERIFY(bridge->beginShortcutCapture(hold));
    QVERIFY(QFile::exists(request));
    auto *timeout = bridge->findChild<QTimer *>(QStringLiteral("shortcutCaptureTimeout"));
    QVERIFY(timeout && timeout->isActive());
    timeout->setInterval(1);
    QTRY_VERIFY(!QFile::exists(request));
    QCOMPARE(guard->stops, 5);
    QVERIFY(!finished.last().at(2).toString().isEmpty());

    QVERIFY(bridge->beginShortcutCapture(hold));
    QVERIFY(QFile::exists(request));
    bridge->applyShortcutCapture(hold, QStringLiteral("left_alt"));
    QVERIFY(!QFile::exists(request));
    QCOMPARE(guard->stops, 6);
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("left_alt"));
    settings->dsettings()->reset();
}


void TestModelUninstall::shortcutCaptureGuardCleanup() {
    auto *settings = EchoFlowSettings::instance();
    const QString hold = QStringLiteral("basic.interaction.keyboard_hold");
    const QString request = configDirectory_.filePath(QStringLiteral("deepin-echoflow-shortcut-capture"));
    FakeShortcutCaptureGuard guard(nullptr);
    {
        SettingsDialog dialog(settings->dsettings(), configDirectory_.filePath(QStringLiteral("control.sock")));
        QVERIFY(dialog.window());
        auto *bridge = qobject_cast<SettingsViewModel *>(dialog.window()->property("settingsBridge").value<QObject *>());
        QVERIFY(bridge);
        bridge->setShortcutCaptureGuard(&guard);
        QVERIFY(bridge->beginShortcutCapture(hold));
        QVERIFY(QFile::exists(request));
    }
    QVERIFY(!QFile::exists(request));
    QCOMPARE(guard.stops, 1);

    {
        const QString missing = configDirectory_.filePath(QStringLiteral("missing-parent/control.sock"));
        SettingsDialog dialog(settings->dsettings(), missing);
        QVERIFY(dialog.window());
        auto *bridge = qobject_cast<SettingsViewModel *>(dialog.window()->property("settingsBridge").value<QObject *>());
        QVERIFY(bridge);
        auto *fake = useFakeShortcutGuard(bridge);
        QSignalSpy finished(bridge, &SettingsViewModel::shortcutCaptureFinished);
        QVERIFY(!bridge->beginShortcutCapture(hold));
        QCOMPARE(fake->stops, 1);
        QVERIFY(!finished.last().at(2).toString().isEmpty());
    }
    if (QGuiApplication::platformName() == QLatin1String("offscreen")) {
        SettingsDialog dialog(settings->dsettings(), configDirectory_.filePath(QStringLiteral("control.sock")));
        QVERIFY(dialog.window());
        auto *bridge = qobject_cast<SettingsViewModel *>(dialog.window()->property("settingsBridge").value<QObject *>());
        QVERIFY(bridge);
        QSignalSpy finished(bridge, &SettingsViewModel::shortcutCaptureFinished);
        bridge->setSystemShortcutQuery([](const QString &, QObject *, SystemShortcutCallback done) { done({true, {}}); });
        dialog.show();
        auto *capture = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_holdShortcutCapture"));
        auto *picker = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_holdFallbackPicker"));
        QVERIFY(capture && picker);
        QTRY_VERIFY(capture->isVisible() && capture->width() > 0);
        const auto point = capture->mapToScene(QPointF(capture->width() / 2, capture->height() / 2)).toPoint();
        QTest::mouseClick(dialog.window(), Qt::LeftButton, Qt::NoModifier, point);
        QTRY_VERIFY(picker->isVisible());
        QVERIFY(!QFile::exists(request));
        QVERIFY(!finished.last().at(2).toString().isEmpty());
        bridge->chooseShortcut(hold, QStringLiteral("left_alt"));
        QCOMPARE(bridge->value(hold).toString(), QStringLiteral("left_alt"));
        QVERIFY(bridge->chooseShortcutText(hold, QStringLiteral("Left Ctrl + F")));
        QCOMPARE(bridge->value(hold).toString(), QStringLiteral("combo_4_102"));
        QVERIFY(bridge->chooseShortcutText(hold, QStringLiteral("Left Shift + Space")));
        QCOMPARE(bridge->value(hold).toString(), QStringLiteral("combo_16_32"));
        QVERIFY(bridge->chooseShortcutText(hold, QStringLiteral("right_super + F5")));
        QCOMPARE(bridge->value(hold).toString(), QStringLiteral("combo_128_65474"));
        QVERIFY(bridge->chooseShortcutText(hold, QStringLiteral("Left Ctrl + +")));
        QCOMPARE(bridge->value(hold).toString(), QStringLiteral("combo_4_43"));
        QVERIFY(!bridge->chooseShortcutText(hold, QStringLiteral("Ctrl + F")));
        QVERIFY(!bridge->chooseShortcutText(hold, QStringLiteral("Left Shift + Tab")));
        QVERIFY(!bridge->chooseShortcutText(hold, QStringLiteral("Left Ctrl +")));
        QVERIFY(!bridge->chooseShortcutText(hold, QStringLiteral("Left Ctrl ++ F")));
        QCOMPARE(bridge->value(hold).toString(), QStringLiteral("combo_4_43"));
        auto *custom = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_holdCustomShortcut"));
        auto *customDialog = dialog.window()->findChild<QObject *>(QStringLiteral("keyboard_holdCustomDialog"));
        auto *customText = dialog.window()->findChild<QObject *>(QStringLiteral("keyboard_holdCustomText"));
        auto *customApply = dialog.window()->findChild<QObject *>(QStringLiteral("keyboard_holdCustomApply"));
        auto *customError = dialog.window()->findChild<QObject *>(QStringLiteral("keyboard_holdCustomError"));
        QVERIFY(custom && customDialog && customText && customApply && customError);
        QTRY_VERIFY(custom->isVisible());
        const auto customPoint = custom->mapToScene(QPointF(custom->width() / 2, custom->height() / 2)).toPoint();
        QTest::mouseClick(dialog.window(), Qt::LeftButton, Qt::NoModifier, customPoint);
        QTRY_VERIFY(customDialog->property("visible").toBool());
        customText->setProperty("text", QStringLiteral("Ctrl + F"));
        QVERIFY(QMetaObject::invokeMethod(customApply, "clicked"));
        QVERIFY(customError->property("visible").toBool());
        customText->setProperty("text", QStringLiteral("Left Ctrl + F"));
        QVERIFY(QMetaObject::invokeMethod(customApply, "clicked"));
        QTRY_VERIFY(!customDialog->property("visible").toBool());
        QCOMPARE(bridge->value(hold).toString(), QStringLiteral("combo_4_102"));
        useFakeShortcutGuard(bridge);
        auto *retry = dialog.window()->findChild<QQuickItem *>(QStringLiteral("keyboard_holdCaptureRetry"));
        QVERIFY(retry);
        QTRY_VERIFY(retry->isVisible());
        const auto retryPoint = retry->mapToScene(QPointF(retry->width() / 2, retry->height() / 2)).toPoint();
        QTest::mouseClick(dialog.window(), Qt::LeftButton, Qt::NoModifier, retryPoint);
        QTRY_VERIFY(QFile::exists(request));
        bridge->cancelShortcutCapture(hold);
        settings->dsettings()->reset();
    }
}


void TestModelUninstall::shortcutCaptureRejectsStaleResults() {
    auto *settings = EchoFlowSettings::instance();
    settings->dsettings()->reset();
    SettingsDialog dialog(settings->dsettings(), configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    auto *bridge = qobject_cast<SettingsViewModel *>(dialog.window()->property("settingsBridge").value<QObject *>());
    QVERIFY(bridge);
    useFakeShortcutGuard(bridge);
    bridge->setSystemShortcutQuery([](const QString &, QObject *, SystemShortcutCallback done) { done({true, {}}); });
    const QString hold = QStringLiteral("basic.interaction.keyboard_hold");
    const QString path = configDirectory_.filePath(QStringLiteral("deepin-echoflow-shortcut-capture"));
    const auto readToken = [&] {
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly)) return QString();
        ShortcutCaptureRequest request;
        const QByteArray data = file.readAll();
        return parseShortcutCaptureRequest(std::string_view(data.constData(), data.size()), &request)
            ? QString::fromStdString(request.token) : QString();
    };
    QVERIFY(bridge->beginShortcutCapture(hold));
    const QString oldToken = readToken();
    QVERIFY(!oldToken.isEmpty());
    bridge->cancelShortcutCapture(hold);
    QVERIFY(bridge->beginShortcutCapture(hold));
    const QString currentToken = readToken();
    QVERIFY(!currentToken.isEmpty());
    QVERIFY(currentToken != oldToken);
    bridge->applyCapturedShortcut(hold, oldToken, QStringLiteral("left_alt"));
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("right_alt"));
    QVERIFY(QFile::exists(path));
    bridge->applyCapturedShortcut(hold, currentToken, QStringLiteral("left_alt"));
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("left_alt"));
    QVERIFY(!QFile::exists(path));
    settings->dsettings()->reset();
    QSignalSpy finished(bridge, &SettingsViewModel::shortcutCaptureFinished);
    QVERIFY(bridge->beginShortcutCapture(hold));
    const QString invalidToken = readToken();
    bridge->applyCapturedShortcut(hold, invalidToken, QStringLiteral("invalid"));
    QCOMPARE(bridge->value(hold).toString(), QStringLiteral("right_alt"));
    QVERIFY(!QFile::exists(path));
    QVERIFY(!finished.last().at(2).toString().isEmpty());
    settings->dsettings()->reset();
}

void TestModelUninstall::settingsPagesMatchDesign() {
    auto *settings = EchoFlowSettings::instance();
    settings->dsettings()->reset();
    SettingsDialog dialog(settings->dsettings(), configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    dialog.show();
    auto *navigation = dialog.window()->findChild<QObject *>(QStringLiteral("settingsNavigation"));
    auto *voice = dialog.window()->findChild<QQuickItem *>(QStringLiteral("voiceOptionsCard"));
    auto *polish = dialog.window()->findChild<QQuickItem *>(QStringLiteral("polishModelCard"));
    QVERIFY(navigation && voice && polish);
    QCOMPARE(navigation->property("count").toInt(), 2);
    QVERIFY(!dialog.window()->findChild<QObject *>(QStringLiteral("advancedSettingsPage")));
    QTRY_VERIFY(voice->isVisible());
    QVERIFY(!polish->isVisible());
    QVERIFY(dialog.window()->setProperty("currentPage", 1));
    QTRY_VERIFY(polish->isVisible());
    QVERIFY(!voice->isVisible());
    settings->dsettings()->option(QStringLiteral("basic.interaction.global_wakeup"))->setValue(false);
    QVERIFY(!settings->keyboardShortcuts().globalWakeup);
    settings->dsettings()->reset();
}

void TestModelUninstall::polishSectionTitleAndHintAlign() {
    SettingsDialog dialog(EchoFlowSettings::instance()->dsettings(),
                          configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    auto *title = dialog.window()->findChild<QQuickItem *>(QStringLiteral("polishModelSectionTitle"));
    auto *hint = dialog.window()->findChild<QQuickItem *>(QStringLiteral("polishModelPrerequisiteHint"));
    QVERIFY(title && hint);
    QCOMPARE(title->x(), hint->x());
}

void TestModelUninstall::modelActionShowsErrors() {
    auto *settings = EchoFlowSettings::instance();
    const auto &catalog = modelCatalog();
    const auto selectedDirectory = settings->modelDirectory(catalog[0]);
    const auto otherDirectory = settings->modelDirectory(catalog[1]);
    std::filesystem::create_directories(selectedDirectory);
    for (const auto &file : catalog[0].files) std::ofstream(selectedDirectory / file).put('x');
    for (const auto &file : catalog[1].files) std::filesystem::remove(otherDirectory / file);
    settings->refreshModelNameItems();
    SettingsDialog dialog(settings->dsettings(), configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    auto *bridge = qobject_cast<SettingsViewModel *>(dialog.window()->property("settingsBridge").value<QObject *>());
    QVERIFY(bridge);
    QSignalSpy changed(bridge, &SettingsViewModel::modelsChanged);
    const QString id = QString::fromStdString(catalog[0].id);
    bridge->modelAction(id, QStringLiteral("uninstall"));
    QVERIFY(changed.size() > 0);
    bool sawError = false;
    for (const QVariant &item : bridge->models(false)) {
        const auto model = item.toMap();
        if (model.value(QStringLiteral("id")).toString() == id)
            sawError = model.value(QStringLiteral("error")).toString() == QStringLiteral("At least one model must remain installed.");
    }
    QVERIFY(sawError);
    for (const auto &file : catalog[0].files) std::filesystem::remove(selectedDirectory / file);
    settings->refreshModelNameItems();
}


void TestModelUninstall::settingsColorsFollowTheme() {
    auto *helper = Dtk::Gui::DGuiApplicationHelper::instance();
    const auto originalType = helper->paletteType();
    const auto restore = qScopeGuard([helper, originalType] { helper->setPaletteType(originalType); });
    helper->setPaletteType(Dtk::Gui::DGuiApplicationHelper::LightType);
    SettingsDialog dialog(EchoFlowSettings::instance()->dsettings(),
                          configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    dialog.show();
    auto *card = dialog.window()->findChild<QObject *>(QStringLiteral("voiceOptionsCard"));
    auto *sidebar = dialog.window()->findChild<QObject *>(QStringLiteral("settingsSidebar"));
    auto *row = dialog.window()->findChild<QObject *>(QStringLiteral("holdShortcutRow"));
    QVERIFY(card && sidebar && row);
    auto *modelCard = dialog.window()->findChild<QQuickItem *>(QStringLiteral("recognitionModelCard"));
    QVERIFY(modelCard);
    auto *title = row->findChild<QObject *>(QStringLiteral("settingsOptionTitle"));
    QVERIFY(title);
    QTRY_VERIFY(!dialog.window()->property("darkTheme").toBool());
    const QColor systemAccent = Dtk::Gui::DGuiApplicationHelper::instance()->applicationPalette(
        Dtk::Gui::DGuiApplicationHelper::LightType).color(QPalette::Highlight);
    QCOMPARE(dialog.window()->property("accent").value<QColor>(), systemAccent);
    const std::function<QQuickItem *(QQuickItem *, const QString &)> findItem =
        [&findItem](QQuickItem *parent, const QString &name) -> QQuickItem * {
            if (parent->objectName() == name) return parent;
            for (auto *child : parent->childItems()) {
                if (auto *found = findItem(child, name)) return found;
            }
            return nullptr;
        };
    QQuickItem *selection = nullptr;
    QTRY_VERIFY((selection = findItem(qobject_cast<QQuickItem *>(modelCard), QStringLiteral("modelSelectionIndicator"))) != nullptr);
    QVERIFY(selection->property("checked").toBool());
    QCOMPARE(card->property("color").value<QColor>(), QColor(Qt::white));
    const QColor lightSidebar = sidebar->property("color").value<QColor>();
    QVERIFY(lightSidebar.blue() > lightSidebar.red());
    QVERIFY(lightSidebar.alphaF() > 0.9 && lightSidebar.alphaF() < 1.0);
    QVERIFY(title->property("color").value<QColor>().lightness() < 128);
    helper->setPaletteType(Dtk::Gui::DGuiApplicationHelper::DarkType);
    QTRY_VERIFY(dialog.window()->property("darkTheme").toBool());
    QVERIFY(card->property("color").value<QColor>().alphaF() < 0.1);
    const QColor darkSidebar = sidebar->property("color").value<QColor>();
    QCOMPARE(darkSidebar, QColor::fromRgbF(0.063, 0.063, 0.063, 0.8));
    const QColor darkPage = dialog.window()->property("pageColor").value<QColor>();
    QCOMPARE(darkPage, QColor::fromRgbF(0.094, 0.094, 0.094, 0.85));
    QVERIFY(darkSidebar != darkPage);
    QVERIFY(title->property("color").value<QColor>().lightness() > 180);
    helper->setPaletteType(Dtk::Gui::DGuiApplicationHelper::LightType);
    QTRY_VERIFY(!dialog.window()->property("darkTheme").toBool());
    QCOMPARE(card->property("color").value<QColor>(), QColor(Qt::white));
}

void TestModelUninstall::settingsWindowInitiallyCentered() {
    SettingsDialog dialog(EchoFlowSettings::instance()->dsettings(),
                          configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    QScreen *screen = QGuiApplication::screenAt(QCursor::pos());
    if (!screen) screen = QGuiApplication::primaryScreen();
    QVERIFY(screen);
    const QRect area = screen->availableGeometry();
    const QPoint expected(area.x() + (area.width() - dialog.window()->width()) / 2,
                          area.y() + (area.height() - dialog.window()->height()) / 2);
    dialog.show();
    QTRY_VERIFY((dialog.window()->position() - expected).manhattanLength() <= 4);
    const QPoint moved = expected + QPoint(15, 15);
    dialog.window()->setPosition(moved);
    dialog.show();
    QCOMPARE(dialog.window()->position(), moved);
}

void TestModelUninstall::titleBarAndSidebarUseAlignedSplit() {
    SettingsDialog dialog(EchoFlowSettings::instance()->dsettings(),
                          configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    QObject *window = dialog.window();
    QCOMPARE(dialog.window()->title(), QStringLiteral("EchoFlow Settings"));
    dialog.show();
    QTRY_VERIFY(dialog.window()->width() > 500);
    auto *titleBar = window->findChild<QQuickItem *>(QStringLiteral("settingsTitleBar"));
    auto *minimize = window->findChild<QQuickItem *>(QStringLiteral("settingsMinimizeButton"));
    auto *close = window->findChild<QQuickItem *>(QStringLiteral("settingsCloseButton"));
    auto *breadcrumb = window->findChild<QQuickItem *>(QStringLiteral("settingsTitleBarBreadcrumb"));
    auto *body = window->findChild<QQuickItem *>(QStringLiteral("settingsBody"));
    auto *sidebar = window->findChild<QQuickItem *>(QStringLiteral("settingsSidebar"));
    auto *sidebarDivider = window->findChild<QQuickItem *>(QStringLiteral("settingsSidebarDivider"));
    auto *splitterHandle = window->findChild<QQuickItem *>(QStringLiteral("settingsSplitterHandle"));
    auto *pageScroll = window->findChild<QQuickItem *>(QStringLiteral("settingsPageScroll"));
    auto *pageBackground = window->findChild<QQuickItem *>(QStringLiteral("settingsPageBackground"));
    auto *recognitionCard = window->findChild<QQuickItem *>(QStringLiteral("recognitionModelCard"));
    auto *voiceCard = window->findChild<QQuickItem *>(QStringLiteral("voiceOptionsCard"));
    auto *voiceStatusCard = window->findChild<QQuickItem *>(QStringLiteral("voiceStatusCard"));
    auto *handsFreeDivider = window->findChild<QQuickItem *>(QStringLiteral("keyboard_hands_freeDivider"));
    auto *mouseHoldDivider = window->findChild<QQuickItem *>(QStringLiteral("long_press_to_talkDivider"));
    auto *microphoneDivider = window->findChild<QQuickItem *>(QStringLiteral("sourceDivider"));
    QVERIFY(titleBar && minimize && close && breadcrumb && body && sidebar && sidebarDivider);
    QCOMPARE(breadcrumb->opacity(), 0.5);
    QVERIFY(splitterHandle && pageScroll && pageBackground);
    QVERIFY(handsFreeDivider && mouseHoldDivider && microphoneDivider);
    QVERIFY(handsFreeDivider->property("visible").toBool());
    QVERIFY(!mouseHoldDivider->property("visible").toBool());
    QVERIFY(!microphoneDivider->property("visible").toBool());
    QVERIFY(sidebar->clip());
    const std::function<QQuickItem *(QQuickItem *, const QString &)> findVisualItem =
        [&findVisualItem](QQuickItem *parent, const QString &name) -> QQuickItem * {
            if (parent->objectName() == name) return parent;
            for (auto *child : parent->childItems()) {
                if (auto *found = findVisualItem(child, name)) return found;
            }
            return nullptr;
        };
    QQuickItem *voiceIcon = nullptr;
    QQuickItem *polishIcon = nullptr;
    QTRY_VERIFY((voiceIcon = findVisualItem(sidebar, QStringLiteral("settingsNavigationIcon0"))) != nullptr);
    QTRY_VERIFY((polishIcon = findVisualItem(sidebar, QStringLiteral("settingsNavigationIcon1"))) != nullptr);
    QCOMPARE(voiceIcon->property("name").toString(), QStringLiteral("voice_input"));
    QCOMPARE(polishIcon->property("name").toString(), QStringLiteral("sidebar_smart_polish"));
    QCOMPARE(voiceIcon->width(), 16.0);
    QCOMPARE(polishIcon->width(), 16.0);
    QVERIFY(minimize->property("hoverEnabled").toBool());
    QVERIFY(close->property("hoverEnabled").toBool());
    QVERIFY(recognitionCard && voiceCard && voiceStatusCard);
    QCOMPARE(titleBar->height(), 40.0);
    QCOMPARE(body->y(), 0.0);
    QCOMPARE(sidebarDivider->x(), 180.0);
    QCOMPARE(sidebarDivider->width(), 0.0);
    QCOMPARE(sidebarDivider->property("color").value<QColor>(), QColor(Qt::transparent));
    QCOMPARE(breadcrumb->x(), 240.0);
    QCOMPARE(recognitionCard->height(), 100.0);
    QCOMPARE(voiceCard->height(), 150.0);
    QCOMPARE(voiceStatusCard->height(), 80.0);
    QVERIFY(voiceCard->height() > 100.0);

    // The single titlebar breadcrumb marker and body pane track the same splitter.
    QVERIFY(window->setProperty("splitterX", 230.0));
    QTRY_COMPARE(sidebar->width(), 230.0);
    QCOMPARE(sidebarDivider->x(), 230.0);
    QCOMPARE(sidebar->width(), pageBackground->x());
    QCOMPARE(pageScroll->x(), pageBackground->x());
    QCOMPARE(breadcrumb->x(), 290.0);
    QVERIFY(sidebar->isVisible());
    QVERIFY(window->setProperty("splitterX", 900.0));
    QTRY_VERIFY(sidebar->width() <= body->width() - 521.0);
    QVERIFY(body->width() - pageScroll->x() >= 520.0);
    QVERIFY(dialog.window()->flags().testFlag(Qt::Window));
}

void TestModelUninstall::downloadProgressRendersSmallValues() {
    auto *settings = EchoFlowSettings::instance();
    SettingsDialog dialog(settings->dsettings(), configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    dialog.show();
    auto *engine = qmlEngine(dialog.window());
    QVERIFY(engine);
    QQmlComponent component(engine, QUrl(QStringLiteral("qrc:/qml/ModelCard.qml")));
    QVERIFY2(component.isReady(), qPrintable(component.errorString()));
    QVariantMap card{{QStringLiteral("id"), QStringLiteral("qwen3-0.6b")},
                     {QStringLiteral("name"), QStringLiteral("Model")},
                     {QStringLiteral("installed"), false},
                     {QStringLiteral("downloading"), true},
                     {QStringLiteral("canUninstall"), false},
                     {QStringLiteral("progress"), QStringLiteral("1.9 MB / 378.3 MB")},
                     {QStringLiteral("progressValue"), 0.005},
                     {QStringLiteral("progressIndeterminate"), false},
                     {QStringLiteral("error"), QString()}};
    auto *item = qobject_cast<QQuickItem *>(component.createWithInitialProperties({
        {QStringLiteral("bridge"), dialog.window()->property("settingsBridge")},
        {QStringLiteral("accent"), dialog.window()->property("accent")},
        {QStringLiteral("showBottomDivider"), false},
        {QStringLiteral("card"), card}}));
    QVERIFY2(item, qPrintable(component.errorString()));
    item->setParentItem(dialog.window()->contentItem());
    item->setWidth(500);
    auto *bar = item->findChild<QQuickItem *>(QStringLiteral("downloadProgressBar"));
    auto *label = item->findChild<QObject *>(QStringLiteral("downloadProgressText"));
    auto *actionButton = item->findChild<QQuickItem *>(QStringLiteral("modelActionButton"));
    auto *actionButtonLabel = item->findChild<QQuickItem *>(QStringLiteral("modelActionButtonLabel"));
    QVERIFY(bar && label && actionButton && actionButtonLabel);
    QVERIFY(actionButton->property("enabled").toBool());
    QCOMPARE(actionButtonLabel->property("color").value<QColor>(), QColor(QStringLiteral("#505761")));
    card[QStringLiteral("downloading")] = false;
    card[QStringLiteral("installed")] = false;
    item->setProperty("card", card);
    QTRY_COMPARE(actionButtonLabel->property("text").toString(), QStringLiteral("Download"));
    QCOMPARE(actionButtonLabel->property("color").value<QColor>(), QColor(QStringLiteral("#505761")));
    card[QStringLiteral("installed")] = true;
    card[QStringLiteral("canUninstall")] = true;
    item->setProperty("card", card);
    QTRY_COMPARE(actionButtonLabel->property("text").toString(), QStringLiteral("Uninstall"));
    QCOMPARE(actionButtonLabel->property("color").value<QColor>(), QColor(QStringLiteral("#ff5736")));
    auto *selection = item->findChild<QQuickItem *>(QStringLiteral("modelSelectionIndicator"));
    auto *rowShadow = item->findChild<QQuickItem *>(QStringLiteral("modelRowBottomShadow"));
    QVERIFY(selection && rowShadow);
    QVERIFY(rowShadow->property("visible").toBool());
    QTRY_VERIFY(bar->width() > 0);
    const auto actionCenter = actionButton->mapToItem(
        dialog.window()->contentItem(), QPointF(actionButton->width() / 2, actionButton->height() / 2));
    const QPoint actionPoint(qRound(actionCenter.x()), qRound(actionCenter.y()));
    QTest::mouseMove(dialog.window(), actionPoint);
    QTRY_VERIFY(actionButton->property("hovered").toBool());
    QTest::mousePress(dialog.window(), Qt::LeftButton, Qt::NoModifier, actionPoint);
    QTRY_VERIFY(actionButton->property("pressed").toBool());
    QTest::mouseRelease(dialog.window(), Qt::LeftButton, Qt::NoModifier, QPoint(5, 5));
    QTRY_VERIFY(!actionButton->property("pressed").toBool());
    QTest::mouseMove(dialog.window(), QPoint(5, 5));
    QTRY_VERIFY(!actionButton->property("hovered").toBool());
    QVERIFY(!selection->property("checked").toBool());
    item->setProperty("selected", true);
    QTRY_VERIFY(selection->property("checked").toBool());
    QTRY_VERIFY(qAbs(bar->property("value").toDouble() - bar->height() / bar->width()) < 0.0001);
    QCOMPARE(label->property("text").toString(), QStringLiteral("1.9 MB / 378.3 MB"));
    card[QStringLiteral("progressValue")] = 0.0;
    item->setProperty("card", card);
    QTRY_COMPARE(bar->property("value").toDouble(), 0.0);
    card[QStringLiteral("progressIndeterminate")] = true;
    item->setProperty("card", card);
    QTRY_VERIFY(bar->property("indeterminate").toBool());
    card[QStringLiteral("progressIndeterminate")] = false;
    card[QStringLiteral("progressValue")] = 0.5;
    item->setProperty("card", card);
    QTRY_COMPARE(bar->property("value").toDouble(), 0.5);
    QVERIFY(!bar->property("indeterminate").toBool());
    delete item;
}

void TestModelUninstall::qmlUninstallConfirmation() {
    auto *settings = EchoFlowSettings::instance();
    const auto &model = polishModelCatalog().front();
    const auto directory = settings->modelDirectory(model);
    std::filesystem::create_directories(directory);
    for (const auto &file : model.files) std::ofstream(directory / file).put('x');
    settings->refreshModelNameItems();
    SettingsDialog dialog(settings->dsettings(), configDirectory_.filePath(QStringLiteral("control.sock")));
    QVERIFY(dialog.window());
    dialog.show();
    auto *prompt = dialog.window()->findChild<QQuickWindow *>(QStringLiteral("modelUninstallDialog"));
    QVERIFY(prompt);
    auto *title = prompt->findChild<QObject *>(QStringLiteral("modelUninstallTitle"));
    auto *message = prompt->findChild<QObject *>(QStringLiteral("modelUninstallMessage"));
    auto *cancel = prompt->findChild<QObject *>(QStringLiteral("modelUninstallCancel"));
    auto *confirm = prompt->findChild<QObject *>(QStringLiteral("modelUninstallConfirm"));
    auto *actions = prompt->findChild<QObject *>(QStringLiteral("modelUninstallActions"));
    QVERIFY(title && message && cancel && confirm && actions);
    QCOMPARE(actions->property("spacing").toInt(), 6);
    QCOMPARE(title->property("text").toString(), QStringLiteral("Uninstall model?"));
    QCOMPARE(message->property("text").toString(), QStringLiteral("This action cannot be undone."));
    QCOMPARE(prompt->modality(), Qt::WindowModal);
    const QVariant id = QString::fromStdString(model.id);
    QVERIFY(QMetaObject::invokeMethod(dialog.window(), "requestModelUninstall", Q_ARG(QVariant, id)));
    QTRY_VERIFY(prompt->isVisible());
    QTest::qWait(100);
    auto *actionsItem = qobject_cast<QQuickItem *>(actions);
    auto *cancelItem = qobject_cast<QQuickItem *>(cancel);
    auto *confirmItem = qobject_cast<QQuickItem *>(confirm);
    QVERIFY(actionsItem && cancelItem && confirmItem);
    const auto actionsTopLeft = actionsItem->mapToItem(nullptr, QPointF(0, 0));
    QCOMPARE(actionsTopLeft.x(), 6.0);
    QCOMPARE(prompt->width() - actionsTopLeft.x() - actionsItem->width(), 6.0);
    QCOMPARE(prompt->height() - actionsTopLeft.y() - actionsItem->height(), 6.0);
    const auto cancelTopLeft = cancelItem->mapToItem(nullptr, QPointF(0, 0));
    const auto confirmTopLeft = confirmItem->mapToItem(nullptr, QPointF(0, 0));
    QCOMPARE(confirmTopLeft.x() - cancelTopLeft.x() - cancelItem->width(), 6.0);
    QVERIFY(QMetaObject::invokeMethod(cancel, "clicked"));
    QTRY_VERIFY(!prompt->isVisible());
    QVERIFY(isModelPresent(directory, model));
    QVERIFY(QMetaObject::invokeMethod(dialog.window(), "requestModelUninstall", Q_ARG(QVariant, id)));
    QTRY_VERIFY(prompt->isVisible());
    QVERIFY(QMetaObject::invokeMethod(confirm, "clicked"));
    QTRY_VERIFY(!prompt->isVisible());
    QVERIFY(!isModelPresent(directory, model));
    settings->dsettings()->reset();
}

void TestModelUninstall::uninstallSelectedModel_data() {
    QTest::addColumn<bool>("polish");
    QTest::newRow("recognition") << false;
    QTest::newRow("polish") << true;
}

void TestModelUninstall::uninstallSelectedModel() {
    QFETCH(bool, polish);
    const auto &catalog = polish ? polishModelCatalog() : modelCatalog();
    const auto &selected = catalog[0];
    const auto &replacement = catalog[1];
    auto *settings = EchoFlowSettings::instance();
    auto *option = settings->modelSelection(selected);
    QVERIFY(option);
    option->setValue(QString::fromStdString(selected.id));
    const auto selectedDirectory = settings->modelDirectory(selected);
    std::filesystem::create_directories(selectedDirectory);
    for (const auto &file : selected.files) {
        std::ofstream(selectedDirectory / file).put('x');
    }
    const auto unrelatedFile = selectedDirectory / "notes.txt";
    std::ofstream(unrelatedFile).put('x');

    const QString controlPath = configDirectory_.filePath(QStringLiteral("control.sock"));
    ModelRowWidget row(&selected, controlPath);
    row.show();
    QPushButton *uninstallButton = nullptr;
    for (auto *button : row.findChildren<QPushButton*>()) {
        if (button->text() == QStringLiteral("Uninstall")) {
            uninstallButton = button;
        }
    }
    QVERIFY(uninstallButton && uninstallButton->isVisible());
    const auto *status = row.findChild<QLabel*>();
    QVERIFY(status);
    if (!polish) {
        uninstallButton->click();
        QVERIFY(isModelPresent(selectedDirectory, selected));
        QCOMPARE(status->text(), QStringLiteral("At least one model must remain installed."));
    }

    const auto replacementDirectory = settings->modelDirectory(replacement);
    std::filesystem::create_directories(replacementDirectory);
    for (const auto &file : replacement.files) {
        std::ofstream(replacementDirectory / file).put('x');
    }
    settings->refreshModelNameItems();
    SettingsDialog settingsDialog(settings->dsettings(), controlPath);
    QVERIFY(settingsDialog.window());
    const QString selectedId = QString::fromStdString(selected.id);
    const QString replacementId = QString::fromStdString(replacement.id);
    option->setValue(replacementId);
    QVERIFY(uninstallButton->isVisible());

    const auto respondToConfirmation = [](int index) {
        QTimer::singleShot(0, [index] {
            auto *dialog = qobject_cast<Dtk::Widget::DDialog*>(QApplication::activeModalWidget());
            QVERIFY(dialog);
            QCOMPARE(dialog->title(), QStringLiteral("Uninstall model?"));
            QCOMPARE(dialog->message(), QStringLiteral("This action cannot be undone."));
            QVERIFY(dialog->closeButtonVisible());
            QCOMPARE(dialog->buttonCount(), 2);
            QCOMPARE(dialog->getButton(0)->text(), QStringLiteral("Cancel"));
            QCOMPARE(dialog->getButton(1)->text(), QStringLiteral("Uninstall"));
            auto *button = dialog->getButton(index);
            QVERIFY(button);
            button->click();
        });
    };
    respondToConfirmation(1);
    uninstallButton->click();
    QVERIFY(!isModelPresent(selectedDirectory, selected));
    QCOMPARE(option->value().toString(), replacementId);
    for (const auto &file : selected.files) {
        std::ofstream(selectedDirectory / file).put('x');
    }
    settings->refreshModelNameItems();
    ModelRowWidget selectedRow(&selected, controlPath);
    selectedRow.show();
    for (auto *button : selectedRow.findChildren<QPushButton*>()) {
        if (button->text() == QStringLiteral("Uninstall")) {
            uninstallButton = button;
        }
    }
    status = selectedRow.findChild<QLabel*>();
    QVERIFY(status && uninstallButton->isVisible());
    option->setValue(selectedId);

    respondToConfirmation(0);
    uninstallButton->click();
    QVERIFY(isModelPresent(selectedDirectory, selected));
    QCOMPARE(option->value().toString(), QString::fromStdString(selected.id));

    {
        ModelUseLock startupLock(controlPath.toStdString());
        QCOMPARE(startupLock.lockForUse(), ModelUseLock::Result::Acquired);
        respondToConfirmation(1);
        uninstallButton->click();
        QVERIFY(isModelPresent(selectedDirectory, selected));
        QCOMPARE(option->value().toString(), selectedId);
        QCOMPARE(status->text(), QStringLiteral("Models are in use. Try again when voice input is idle."));
    }
    // Make the config path unwritable even when tests run as root. The model
    // directories remain writable and QSettings still has cached values.
    const QString configPath = settings->configPath();
    const QString configBackup = configPath + QStringLiteral(".backup");
    QVERIFY(QFile::rename(configPath, configBackup));
    QVERIFY(QDir().mkdir(configPath));
    respondToConfirmation(1);
    uninstallButton->click();
    QVERIFY(QDir().rmdir(configPath));
    QVERIFY(QFile::rename(configBackup, configPath));
    QCOMPARE(status->text(), QStringLiteral("Could not save the model settings."));
    QVERIFY(isModelPresent(selectedDirectory, selected));
    QCOMPARE(option->value().toString(), selectedId);
    QCOMPARE(option->value().toString(), selectedId);

    respondToConfirmation(1);
    uninstallButton->click();
    QVERIFY(!isModelPresent(selectedDirectory, selected));
    QVERIFY(isModelPresent(replacementDirectory, replacement));
    QVERIFY(std::filesystem::exists(unrelatedFile));
    QVERIFY(uninstallButton->isHidden());
    QCOMPARE(option->value().toString(), replacementId);
    QCOMPARE(option->value().toString(), replacementId);
    QVERIFY(!option->data(QStringLiteral("items")).toMap().value(QStringLiteral("keys")).toStringList().contains(selectedId));
    QCOMPARE(option->data(QStringLiteral("items")).toMap().value(QStringLiteral("keys")).toStringList(),
             QStringList{replacementId});
    const auto streamOption = settings->dsettings()->option(
        QStringLiteral("basic.recognition.stream_transcription"));
    QVERIFY(streamOption);
    streamOption->setValue(!streamOption->defaultValue().toBool());
    settings->dsettings()->reset();
    settings->sync();
    QCOMPARE(streamOption->value(), streamOption->defaultValue());
    QCOMPARE(option->value().toString(), replacementId);
    QCOMPARE(option->value().toString(), replacementId);
    QTRY_COMPARE(QSettings(configPath, QSettings::IniFormat)
                     .value(option->key() + QStringLiteral("/value")).toString(), replacementId);

    ModelRowWidget lastRow(&replacement, controlPath);
    lastRow.show();
    QPushButton *lastUninstallButton = nullptr;
    for (auto *button : lastRow.findChildren<QPushButton*>()) {
        if (button->text() == QStringLiteral("Uninstall")) {
            lastUninstallButton = button;
        }
    }
    QVERIFY(lastUninstallButton && lastUninstallButton->isVisible());
    if (polish) {
        const auto enabled = settings->dsettings()->option(QStringLiteral("basic.polish.enabled"));
        QVERIFY(enabled);
        QObject *polishSwitch = settingsDialog.window()->findChild<QObject *>(QStringLiteral("polishEnabledSwitch"));
        QVERIFY(polishSwitch && polishSwitch->property("enabled").toBool());
        enabled->setValue(true);
        QVERIFY(polishSwitch->property("checked").toBool());
        respondToConfirmation(1);
        lastUninstallButton->click();
        QVERIFY(!isModelPresent(replacementDirectory, replacement));
        QVERIFY(option->value().toString().isEmpty());
        QVERIFY(!enabled->value().toBool());
        QVERIFY(!polishSwitch->property("enabled").toBool());
        QVERIFY(!polishSwitch->property("checked").toBool());
        QCOMPARE(option->data(QStringLiteral("items")).toMap().value(QStringLiteral("keys")).toStringList().size(), 0);
        const QSettings saved(configPath, QSettings::IniFormat);
        QCOMPARE(saved.value(enabled->key() + QStringLiteral("/value")), QVariant(false));
        QCOMPARE(saved.value(option->key() + QStringLiteral("/value"), replacementId).toString(),
                 QStringLiteral(""));
    } else {
        lastUninstallButton->click();
        QVERIFY(isModelPresent(replacementDirectory, replacement));
        QCOMPARE(option->value().toString(), replacementId);
    }
}

QTEST_MAIN(TestModelUninstall)
#include "test_model_uninstall.moc"
