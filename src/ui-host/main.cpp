// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <utility>

#include <QAction>
#include <QCommandLineParser>
#include <QDebug>
#include <DIconTheme>
#include <QDir>
#include <QDBusConnection>
#include <QDBusError>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QIcon>
#include <QMessageBox>
#include <QPointer>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QSaveFile>
#include <QSize>
#include <QScreen>
#include <QRect>
#include <QScopeGuard>
#include <QSet>
#include <QSettings>
#include <QMap>
#include <QSocketNotifier>
#include <QStandardPaths>
#include <QString>
#include <QTimer>
#include <QTextStream>
#include <QUrl>
#include <QWindow>

#include <DSettings>
#include <DSettingsOption>
#include <DApplication>
#include <DGuiApplicationHelper>
#include <DPalette>

#include "CapsuleController.h"
#include "CapsuleWindowPolicy.h"
#include "ProjectPaths.h"
#include "EchoFlowSettings.h"
#include "common/FeatureState.h"
#include "LongPressDetector.h"
#include "Logging.h"
#include "ModelDownloadCoordinator.h"
#include "ModelSetupAdapter.h"
#include "OnboardingDialog.h"
#include "OnboardingSetupController.h"
#include "OnboardingState.h"
#include "PointerEventSource.h"
#include "SettingsDialog.h"
#include "SmartPolishPromptController.h"
#include "SetupCommandRunner.h"
#include "UiActivationHost.h"
#include "UiDbusAdaptor.h"
#include "DockItemVisibility.h"
#include "UiSocketServer.h"

namespace {

// The focus hint is a DTK-styled QML pill (EchoFlowHint.qml) so it matches
// the capsule; it is transparent for input so the press that starts a long
// press still reaches the text field under it.

QtMessageHandler previousMessageHandler = nullptr;

void echoflowMessageHandler(QtMsgType type, const QMessageLogContext &context, const QString &message) {
    if (message == QStringLiteral(
                       "setHighDpiScaleFactorRoundingPolicy must be called before creating the QGuiApplication instance")) {
        return;
    }

    if (previousMessageHandler) {
        previousMessageHandler(type, context, message);
        return;
    }
    qt_message_output(type, context, message);
}

bool setDtkSingleInstance(const QString &key) {
    return Dtk::Gui::DGuiApplicationHelper::setSingleInstance(key);
}

void logDuplicateInstanceExit() {
    qCInfo(echoFlowUiLog) << "deepin-echoflow-ui is already running; exiting duplicate instance";
}

bool isUsableRuntimeDirectory(const std::string &path) {
    struct stat st {};
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode) &&
           access(path.c_str(), W_OK | X_OK) == 0;
}

std::string runtimeDir() {
    std::string runUserDir = "/run/user/" + std::to_string(getuid());
    if (isUsableRuntimeDirectory(runUserDir)) {
        return runUserDir;
    }
    if (const char *runtime = std::getenv("XDG_RUNTIME_DIR")) {
        if (runtime[0] != '\0' && isUsableRuntimeDirectory(runtime)) {
            return runtime;
        }
    }
    return "/tmp";
}

std::string defaultUiSocketPath() {
    return runtimeDir() + "/deepin-echoflow-ui.sock";
}

QString defaultUiLockPath() {
    return QString::fromStdString(runtimeDir() + "/deepin-echoflow-ui.instance");
}

QString defaultQmlPath() {
    return QStringLiteral("qrc:/qml/EchoFlowTooltip.qml");
}

std::string defaultControlSocketPath() {
    return runtimeDir() + "/deepin-echoflow-control.sock";
}

std::string defaultWakeupSocketPath() {
    return runtimeDir() + "/deepin-echoflow-wakeup.sock";
}

QString defaultConfigPath() {
    return QString::fromStdString(echoflow::projectConfigPath(
        QStandardPaths::writableLocation(QStandardPaths::ConfigLocation).toStdString()).string());
}

// Fire-and-forget datagram to the deepin-echoflow-service control socket, mirroring the
// fcitx addon's sendControlCommand. A throwaway bound client path is used so the
// service's reply lands on a path we unlink (-> FileNotFoundError, caught) rather
// than an abstract autobind address (-> ECONNREFUSED, which would crash the service).
bool sendControlCommand(const QString &controlPath, std::string_view command) {
    const QByteArray serverPath = controlPath.toLocal8Bit();
    if (serverPath.size() >= static_cast<int>(sizeof(sockaddr_un::sun_path))) {
        qCWarning(echoFlowUiLog) << "Control command path exceeds UNIX socket limit";
        return false;
    }

    static std::atomic<long long> seq{0};
    const std::string clientPath = runtimeDir() + "/deepin-echoflow-ui-ctrl-" +
                                   std::to_string(getpid()) + "-" +
                                   std::to_string(seq.fetch_add(1)) + ".sock";
    if (clientPath.size() >= sizeof(sockaddr_un::sun_path)) {
        qCWarning(echoFlowUiLog) << "Control command client path exceeds UNIX socket limit";
        return false;
    }

    const int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0) {
        qCWarning(echoFlowUiLog) << "Cannot create control command socket:" << std::strerror(errno);
        return false;
    }

    sockaddr_un server{};
    sockaddr_un client{};
    server.sun_family = AF_UNIX;
    std::strncpy(server.sun_path, serverPath.constData(), sizeof(server.sun_path) - 1);
    client.sun_family = AF_UNIX;
    std::strncpy(client.sun_path, clientPath.c_str(), sizeof(client.sun_path) - 1);

    unlink(clientPath.c_str());
    bool ok = bind(fd, reinterpret_cast<sockaddr *>(&client), sizeof(client)) == 0;
    if (!ok) {
        qCWarning(echoFlowUiLog) << "Cannot bind control command socket:" << std::strerror(errno);
    }
    if (ok) {
        ok = sendto(fd, command.data(), command.size(), 0,
                    reinterpret_cast<sockaddr *>(&server), sizeof(server)) >= 0;
        if (!ok) {
            const auto separator = command.find(' ');
            const std::string_view commandName = command.substr(0, separator);
            qCWarning(echoFlowUiLog) << "Control command send failed:" << commandName
                                     << std::strerror(errno);
        }
    }
    close(fd);
    unlink(clientPath.c_str());
    return ok;
}

class ThemeBridge final : public QObject {
    Q_OBJECT
    Q_PROPERTY(QColor capsuleBackground READ capsuleBackground NOTIFY paletteChanged)
    Q_PROPERTY(QColor capsuleBorder READ capsuleBorder NOTIFY paletteChanged)
    Q_PROPERTY(QColor capsuleText READ capsuleText NOTIFY paletteChanged)
    Q_PROPERTY(QColor accent READ accent NOTIFY paletteChanged)
    Q_PROPERTY(QColor accentText READ accentText NOTIFY paletteChanged)
public:
    explicit ThemeBridge(QObject *parent = nullptr)
        : QObject(parent)
    {
        auto *helper = Dtk::Gui::DGuiApplicationHelper::instance();
        connect(helper, &Dtk::Gui::DGuiApplicationHelper::applicationPaletteChanged,
                this, &ThemeBridge::paletteChanged);
        connect(helper, &Dtk::Gui::DGuiApplicationHelper::themeTypeChanged,
                this, &ThemeBridge::paletteChanged);
    }

    QColor capsuleBackground() const {
        return palette().color(QPalette::ToolTipBase);
    }

    QColor capsuleBorder() const {
        return palette().color(Dtk::Gui::DPalette::FrameBorder);
    }

    QColor capsuleText() const {
        return palette().color(QPalette::ToolTipText);
    }

    QColor accent() const {
        return palette().color(QPalette::Highlight);
    }

    QColor accentText() const {
        return palette().color(QPalette::HighlightedText);
    }

signals:
    void paletteChanged();

private:
    Dtk::Gui::DPalette palette() const {
        return Dtk::Gui::DGuiApplicationHelper::instance()->applicationPalette();
    }
};


} // namespace

int main(int argc, char **argv) {
    UiLogManager logManager;
    previousMessageHandler = qInstallMessageHandler(echoflowMessageHandler);

    Dtk::Widget::DApplication app(argc, argv);
    auto dciSearchPaths = Dtk::Gui::DIconTheme::dciThemeSearchPaths();
    dciSearchPaths.prepend(QStringLiteral(":/dsg"));
    Dtk::Gui::DIconTheme::setDciThemeSearchPaths(dciSearchPaths);
    app.setApplicationName(QStringLiteral("deepin-echoflow-ui"));
    app.setOrganizationName(QStringLiteral("deepin"));
    app.setApplicationDisplayName(QStringLiteral("EchoFlow"));
    app.setQuitOnLastWindowClosed(false);
    app.loadTranslator();

    QIcon appIcon;
    constexpr int kAppIconSizes[] = {16, 24, 32, 48, 64, 96, 128, 256, 512};
    for (const int iconSize : kAppIconSizes) {
        const QString iconPath = QStringLiteral(":/icons/%1x%1/deepin-echoflow.svg").arg(iconSize);
        appIcon.addFile(iconPath, QSize(iconSize, iconSize));
    }
    app.setWindowIcon(appIcon);

    QCommandLineParser parser;
    parser.setApplicationDescription(QStringLiteral("deepin-echoflow QML tooltip host"));
    parser.addHelpOption();

    QCommandLineOption activateOption(
        QStringLiteral("activate"),
        QStringLiteral("Open onboarding or settings in the running UI host"));
    QCommandLineOption guideOption(
        QStringLiteral("guide"),
        QStringLiteral("Open the usage guide in the running UI host"));
    QCommandLineOption dockMenuOption(
        QStringLiteral("print-dock-menu"),
        QStringLiteral("Print the localized Dock context menu as JSON and exit"));
    QCommandLineOption qmlOption(QStringLiteral("qml"), QStringLiteral("QML file path"), QStringLiteral("path"),
                                 defaultQmlPath());
    QCommandLineOption configOption(
        QStringLiteral("config"), QStringLiteral("Path to deepin-echoflow.conf"),
        QStringLiteral("path"), defaultConfigPath());
    parser.addOption(activateOption);
    parser.addOption(guideOption);
    parser.addOption(dockMenuOption);
    parser.addOption(qmlOption);
    parser.addOption(configOption);
    parser.process(app);

    if (parser.isSet(dockMenuOption)) {
        UiDbusAdaptor menuAdaptor(&app);
        QTextStream output(stdout);
        output << menuAdaptor.DockMenu() << Qt::endl;
        return 0;
    }

    bool pendingActivation = parser.isSet(activateOption);
    bool pendingGuide = parser.isSet(guideOption);
    if (pendingActivation) {
        QString dockError;
        if (!echoflow::showDockItem(&dockError)) {
            qCWarning(echoFlowUiLog) << "Could not show the EchoFlow Dock item before activation:"
                                     << dockError;
        } else {
            if (!echoflow::setFeatureEnabled(true)) {
                qCWarning(echoFlowUiLog) << "Failed to write feature-enabled state file";
            }
        }
    }
    if (!echoflow::isFeatureEnabled() && !pendingActivation && !pendingGuide) {
        qCInfo(echoFlowUiLog) << "EchoFlow UI resident startup disabled by Dock plugin state";
        return 0;
    }
    bool uiReady = false;
    std::function<void()> activationHandler;
    std::function<void()> guideHandler;
    UiActivationHost activationHost(defaultUiLockPath());
    QObject::connect(&activationHost, &UiActivationHost::activateRequested,
                     &app, [&] {
        if (uiReady && activationHandler) {
            activationHandler();
        } else {
            pendingActivation = true;
        }
    });
    QObject::connect(&activationHost, &UiActivationHost::guideRequested,
                     &app, [&] {
        if (uiReady && guideHandler) {
            guideHandler();
        } else {
            pendingGuide = true;
        }
    });

    QString activationError;
    const auto activationRequest = pendingGuide
        ? UiActivationServer::Request::Guide
        : pendingActivation ? UiActivationServer::Request::Activate
                            : UiActivationServer::Request::None;
    const UiActivationServer::Result activationResult =
        activationHost.acquire(activationRequest, &activationError);
    if (activationResult == UiActivationServer::Result::ActivatedExisting) {
        qCDebug(echoFlowUiLog) << "Forwarded activation request to existing UI instance";
        return 0;
    }
    if (activationResult == UiActivationServer::Result::Failed) {
        qCCritical(echoFlowUiLog) << "failed to acquire deepin-echoflow UI activation endpoint"
                                  << defaultUiLockPath() << ":" << activationError;
        return 1;
    }

    // UiActivationHost is the authoritative instance endpoint. Keep DTK's
    // guard as a secondary safety check only after this process is primary.
    if (!setDtkSingleInstance(QStringLiteral("deepin-echoflow-ui"))) {
        logDuplicateInstanceExit();
        return 0;
    }

    UiDbusAdaptor dbusAdaptor(&app);
    auto sessionBus = QDBusConnection::sessionBus();
    if (!sessionBus.registerService(QStringLiteral("org.deepin.EchoFlow.UI"))
        || !sessionBus.registerObject(QStringLiteral("/org/deepin/EchoFlow/UI"), &app,
                                      QDBusConnection::ExportAdaptors)) {
        qCCritical(echoFlowUiLog) << "failed to register EchoFlow UI D-Bus endpoint"
                                  << sessionBus.lastError().message();
        return 1;
    }
    QObject::connect(&dbusAdaptor, &UiDbusAdaptor::activateRequested, &app, [&] {
        if (uiReady && activationHandler) activationHandler();
        else pendingActivation = true;
    });
    QObject::connect(&dbusAdaptor, &UiDbusAdaptor::guideRequested, &app, [&] {
        if (uiReady && guideHandler) guideHandler();
        else pendingGuide = true;
    });
    QObject::connect(&dbusAdaptor, &UiDbusAdaptor::quitRequested,
                     &app, &QCoreApplication::quit);

    const QString configPath = QFileInfo(parser.value(configOption)).absoluteFilePath();
    const QString shortcutOverride = QString::fromStdString(
        echoflow::voiceShortcutOverridePath(runtimeDir()).string());
    const bool customConfig = parser.isSet(configOption);
    const auto removeShortcutOverride = qScopeGuard([&] {
        if (customConfig) QFile::remove(shortcutOverride);
    });
    if (customConfig) {
        QSaveFile file(shortcutOverride);
        const auto record = QByteArray::number(getpid()) + '\n' + QFile::encodeName(configPath);
        if (!file.open(QIODevice::WriteOnly)
            || !file.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner)
            || file.write(record) != record.size() || !file.commit()) {
            qCCritical(echoFlowUiLog) << "failed to publish the custom voice shortcut configuration";
            return 1;
        }
    } else {
        QFile::remove(shortcutOverride);
    }
    if (!echoflow::EchoFlowSettings::instance()->init(configPath)) {
        QMessageBox::critical(nullptr, QStringLiteral("EchoFlow"),
                              QObject::tr("Failed to load the settings schema."));
        return 1;
    }

    OnboardingState onboardingState;
    const QString controlPath = QString::fromStdString(defaultControlSocketPath());
    QObject::connect(echoflow::EchoFlowSettings::instance(), &echoflow::EchoFlowSettings::microphoneFallbackToSystem,
                     &app, [controlPath] { sendControlCommand(controlPath, "RELOAD_SETTINGS"); });
    const QString wakeupPath = QString::fromStdString(defaultWakeupSocketPath());
    CapsuleController controller([controlPath, wakeupPath](std::string_view command) {
        const bool wakeup = command == "CTRL_DOWN" || command == "START"
            || command == "STOP";
        return sendControlCommand(wakeup ? wakeupPath : controlPath, command);
    });
    controller.setVoiceUiEnabled(onboardingState.isComplete());
    QPointer<QScreen> voiceScreen;
    QObject::connect(&controller, &CapsuleController::capsulePlacementChanged,
                     &app, [&voiceScreen](QScreen *screen, QPoint) {
        voiceScreen = screen;
    });
    ThemeBridge theme;
    auto disconnectThemeSignals = [&theme]() {
        auto *helper = Dtk::Gui::DGuiApplicationHelper::instance();
        QObject::disconnect(helper, &Dtk::Gui::DGuiApplicationHelper::applicationPaletteChanged,
                            &theme, &ThemeBridge::paletteChanged);
        QObject::disconnect(helper, &Dtk::Gui::DGuiApplicationHelper::themeTypeChanged,
                            &theme, &ThemeBridge::paletteChanged);
    };
    SmartPolishPromptController smartPolishPrompt(
        echoflow::EchoFlowSettings::instance()->dsettings(), onboardingState.path());
    QQmlApplicationEngine engine;
    engine.rootContext()->setContextProperty(QStringLiteral("smartPolishPromptController"), &smartPolishPrompt);
    engine.rootContext()->setContextProperty(QStringLiteral("tooltipController"), &controller);
    engine.rootContext()->setContextProperty(QStringLiteral("theme"), &theme);
    const QString qmlValue = parser.value(qmlOption);
    const QUrl qmlUrl = qmlValue.startsWith(QStringLiteral("qrc:"))
                            ? QUrl(qmlValue)
                            : QUrl::fromLocalFile(qmlValue);
    engine.load(qmlUrl);
    if (engine.rootObjects().isEmpty()) {
        return 2;
    }
    if (auto *capsuleWindow = qobject_cast<QWindow *>(engine.rootObjects().first())) {
        configureCapsuleWindow(capsuleWindow, controller);
    }
    engine.load(QUrl(QStringLiteral("qrc:/qml/EchoFlowHint.qml")));
    if (engine.rootObjects().size() < 2) {
        qCCritical(echoFlowUiLog) << "failed to load EchoFlowHint.qml";
        return 2;
    }
    engine.load(QUrl(QStringLiteral("qrc:/qml/SmartPolishPrompt.qml")));
    if (engine.rootObjects().size() < 3) {
        qCCritical(echoFlowUiLog) << "failed to load SmartPolishPrompt.qml";
        return 2;
    }
    auto *smartPolishWindow = qobject_cast<QWindow *>(engine.rootObjects().at(2));
    if (!smartPolishWindow) {
        qCCritical(echoFlowUiLog) << "SmartPolishPrompt.qml did not create a window";
        return 2;
    }
    PromptWindowPlacement *promptPlacement = configurePromptWindow(smartPolishWindow);
    if (!promptPlacement) {
        qCCritical(echoFlowUiLog) << "failed to configure SmartPolishPrompt placement";
        return 2;
    }
    // The hint pill floats above the caret line and must never swallow the
    // press that anchors a long press.
    if (auto *hintWindow = qobject_cast<QWindow *>(engine.rootObjects().at(1))) {
        hintWindow->setFlag(Qt::WindowTransparentForInput, true);
    }

    UiSocketServer server(QString::fromStdString(defaultUiSocketPath()), &controller);
    QString error;
    if (!server.start(&error)) {
        qCCritical(echoFlowUiLog) << error;
        return 1;
    }

    // Press-and-hold in a text field records until the button is released.
    const auto buttonSource = PointerEventSource::createForSession();
    LongPressDetector longPress(
        [&buttonSource] {
            return buttonSource ? buttonSource->pointerPosition() : QPoint{};
        },
        [&controller] { return controller.idle(); });
    longPress.setPointerInActiveWindow([&buttonSource] {
        return buttonSource && buttonSource->pointerInActiveWindow();
    });
    QObject::connect(&controller, &CapsuleController::inputFocusChanged,
                     &longPress, &LongPressDetector::handleInputFocus);
    if (buttonSource) {
        QObject::connect(buttonSource.get(), &PointerEventSource::leftPressed,
                         &longPress, [&controller, &longPress](QPoint position) {
                             controller.notePointerPress(position);
                             longPress.handlePress(position);
                         });
        QObject::connect(buttonSource.get(), &PointerEventSource::leftReleased,
                         &longPress, &LongPressDetector::handleRelease);
        QObject::connect(buttonSource.get(), &PointerEventSource::activeChanged,
                         &longPress, [&](bool active) {
                             longPress.setEnabled(active);
                             controller.setLongPressHint(active);
                         });
    }
    std::uint64_t mouseRequest = 0;
    QObject::connect(&longPress, &LongPressDetector::holdStarted, &app, [&] {
        mouseRequest = std::chrono::steady_clock::now().time_since_epoch().count();
        if (!sendControlCommand(wakeupPath, "START_MOUSE " + std::to_string(mouseRequest))) {
            mouseRequest = 0;
        }
    });
    const auto endMouseHold = [&](const char *command) {
        if (const auto request = std::exchange(mouseRequest, 0)) {
            sendControlCommand(wakeupPath, command + std::to_string(request));
        }
    };
    QObject::connect(&longPress, &LongPressDetector::holdFinished, &app,
                     [&] { endMouseHold("STOP_MOUSE "); });
    QObject::connect(&longPress, &LongPressDetector::holdCancelled, &app,
                     [&] { endMouseHold("CANCEL_MOUSE "); });

    auto *interactionSettings = echoflow::EchoFlowSettings::instance()->dsettings();
    const auto interactionEnabled = [interactionSettings](const QString &key) {
        auto option = interactionSettings ? interactionSettings->option(key) : nullptr;
        return !option || option->value().toBool();
    };
    const QString longPressKey = QStringLiteral("basic.interaction.long_press_to_talk");
    const QString focusHintKey = QStringLiteral("basic.interaction.focus_hint");
    auto applyInteractionSettings = [&] {
        bool longPressActive = false;
        if (buttonSource) {
            if (interactionEnabled(longPressKey)) {
                longPressActive = buttonSource->start();
            } else {
                buttonSource->stop();
            }
        }
        longPress.setEnabled(longPressActive);
        controller.setLongPressHint(longPressActive);
        controller.setFocusHintEnabled(interactionEnabled(focusHintKey));
        const auto shortcuts = echoflow::EchoFlowSettings::instance()->keyboardShortcuts();
        using echoflow::VoiceShortcut;
        if (!shortcuts.globalWakeup) {
            controller.setShortcutHint(longPressActive ? QObject::tr("Hold the left mouse button to talk")
                                                        : QStringLiteral(""));
        } else if (shortcuts.hold == VoiceShortcut::RightCtrl && shortcuts.handsFree == VoiceShortcut::None) {
            controller.setShortcutHint({});
        } else if (shortcuts.handsFree != VoiceShortcut::None) {
            controller.setShortcutHint(QObject::tr("Press %1 to start speaking")
                .arg(echoflow::voiceShortcutLabel(shortcuts.handsFree)));
        } else if (shortcuts.hold != VoiceShortcut::None) {
            controller.setShortcutHint(QObject::tr("Hold %1 to talk")
                .arg(echoflow::voiceShortcutLabel(shortcuts.hold)));
        } else {
            controller.setShortcutHint(longPressActive ? QObject::tr("Hold the left mouse button to talk")
                                                        : QStringLiteral(""));
        }
    };
    if (interactionSettings) {
        for (const QString &key : {longPressKey, focusHintKey,
                                  QString::fromLatin1(echoflow::kKeyboardHoldKey),
                                  QString::fromLatin1(echoflow::kKeyboardHandsFreeKey),
                                  QString::fromLatin1(echoflow::kGlobalWakeupKey)}) {
            if (auto option = interactionSettings->option(key)) {
                QObject::connect(option.data(), &Dtk::Core::DSettingsOption::valueChanged,
                                 &app, applyInteractionSettings);
            }
        }
    }
    applyInteractionSettings();

    // Keep an internal action so Settings can route its Usage Guide link to
    // the same onboarding replay without creating a second system tray icon.
    QAction guideAction(&app);

    QProcessSetupCommandRunner setupCommandRunner;
    const QString configDir = QFileInfo(configPath).absolutePath();
    ModelSetupAdapter modelSetupAdapter(
        configDir,
        [] {
            auto *settings = echoflow::EchoFlowSettings::instance()->dsettings();
            if (!settings) {
                return QStringLiteral("hf-mirror");
            }
            auto option = settings->option(QStringLiteral("basic.model.mirror"));
            const QString mirror = option ? option->value().toString() : QString();
            return mirror.isEmpty() ? QStringLiteral("hf-mirror") : mirror;
        });
    if (auto *settings = echoflow::EchoFlowSettings::instance()->dsettings()) {
        const auto option = settings->option(QStringLiteral("basic.model.model_name"));
        if (option) modelSetupAdapter.setSelectedModelId(option->value().toString());
    }
    modelSetupAdapter.observeCoordinator(
        echoflow::ModelDownloadCoordinator::instance());
    OnboardingSetupController onboardingController(
        &modelSetupAdapter, &setupCommandRunner, &onboardingState);
    QObject::connect(&onboardingController, &OnboardingSetupController::setupComplete,
                     &app, [&controller] { controller.setVoiceUiEnabled(true); });
    QObject::connect(&onboardingController, &OnboardingSetupController::modelAutoSelected,
                     &app, [](const QString &modelId) {
        auto *settings = echoflow::EchoFlowSettings::instance()->dsettings();
        if (!settings)
            return;
        const auto option = settings->option(QStringLiteral("basic.model.model_name"));
        if (option)
            option->setValue(modelId);
        echoflow::EchoFlowSettings::instance()->sync();
    });

    bool shuttingDown = false;
    QMap<QString, QVariant> settingsBaseline;
    QSet<QString> settingsNeedingReload;
    const auto readSettingsSnapshot = [&configPath] {
        QSettings file(configPath, QSettings::IniFormat);
        QMap<QString, QVariant> snapshot;
        for (const QString &key : file.allKeys()) snapshot.insert(key, file.value(key));
        return snapshot;
    };
    const QSet<QString> runtimeSettingKeys{
        QStringLiteral("basic.recording.source"),
        QStringLiteral("basic.recording.min_record_seconds"),
        QStringLiteral("basic.recording.rate"),
        QStringLiteral("basic.recording.channels"),
        QStringLiteral("basic.recording.format"),
        QStringLiteral("basic.recognition.language"),
        QStringLiteral("basic.recognition.hotwords"),
        QStringLiteral("basic.recognition.noise_suppression"),
        QStringLiteral("basic.recognition.stream_step_ms"),
        QStringLiteral("advanced.vad.backend"),
        QStringLiteral("advanced.vad.threshold"),
        QStringLiteral("advanced.vad.end_threshold"),
        QStringLiteral("advanced.vad.min_speech_ms"),
        QStringLiteral("advanced.vad.min_silence_ms"),
        QStringLiteral("advanced.storage.save_live_debug_audio"),
        QStringLiteral("advanced.storage.recordings_dir"),
        QStringLiteral("advanced.storage.log_transcripts"),
        QStringLiteral("other.output.punctuation_mode"),
        QStringLiteral("other.output.english_number_spacing")};
    QPointer<echoflow::SettingsDialog> settingsDialog;
    QPointer<OnboardingDialog> onboardingDialog;
    QObject::connect(&server, &UiSocketServer::shortcutCaptured, &app,
                     [&settingsDialog](const QString &key, const QString &token, const QString &shortcutId) {
        if (settingsDialog) settingsDialog->applyShortcutCapture(key, token, shortcutId);
    });
    auto openSettings = [&](int page) {
        if (!settingsDialog) {
            auto *settings = echoflow::EchoFlowSettings::instance()->dsettings();
            echoflow::EchoFlowSettings::instance()->sync();
            settingsBaseline = readSettingsSnapshot();
            settingsNeedingReload.clear();
            settingsDialog = new echoflow::SettingsDialog(settings, controlPath, &app);
            QObject::connect(settings, &Dtk::Core::DSettings::valueChanged,
                             settingsDialog,
                             [settings, &settingsBaseline, &settingsNeedingReload, &readSettingsSnapshot,
                              &runtimeSettingKeys, controlPath, &shuttingDown](const QString &key) {
                if (key == QLatin1String(echoflow::kKeyboardHoldKey)
                    || key == QLatin1String(echoflow::kKeyboardHandsFreeKey)
                    || key == QLatin1String(echoflow::kGlobalWakeupKey)) {
                    return;
                }

                echoflow::EchoFlowSettings::instance()->sync();
                const auto currentSettings = readSettingsSnapshot();
                const QString persistedKey = key + QStringLiteral("/value");
                const bool valueChanged = settingsBaseline.contains(persistedKey)
                    != currentSettings.contains(persistedKey)
                    || settingsBaseline.value(persistedKey) != currentSettings.value(persistedKey);
                if (runtimeSettingKeys.contains(key)) {
                    if (valueChanged && !shuttingDown) {
                        sendControlCommand(controlPath, "APPLY_RUNTIME_SETTINGS");
                        settingsBaseline.insert(persistedKey, currentSettings.value(persistedKey));
                    }
                    settingsNeedingReload.remove(key);
                    return;
                }

                if (valueChanged) settingsNeedingReload.insert(key);
                else settingsNeedingReload.remove(key);
            });
            QObject::connect(settingsDialog, &echoflow::SettingsDialog::usageGuideRequested,
                             &guideAction, &QAction::trigger);
            QObject::connect(settingsDialog, &echoflow::SettingsDialog::closed, &app,
                             [&, dialog = QPointer<echoflow::SettingsDialog>(settingsDialog)]() {
                if (!dialog || settingsDialog != dialog)
                    return;
                echoflow::EchoFlowSettings::instance()->sync();
                const auto currentSettings = readSettingsSnapshot();
                bool requiresReload = false;
                for (const QString &changedKey : settingsNeedingReload) {
                    const QString persistedKey = changedKey + QStringLiteral("/value");
                    if (settingsBaseline.contains(persistedKey) != currentSettings.contains(persistedKey)
                        || settingsBaseline.value(persistedKey) != currentSettings.value(persistedKey)) {
                        requiresReload = true;
                        break;
                    }
                }
                if (!shuttingDown && requiresReload) {
                    sendControlCommand(controlPath, "RELOAD_SETTINGS");
                }
                settingsBaseline = currentSettings;
                settingsNeedingReload.clear();
            });
        }
        echoflow::EchoFlowSettings::instance()->refreshModelNameItems();
        settingsDialog->setCurrentPage(page);
        settingsDialog->show();
        settingsDialog->raise();
        settingsDialog->activateWindow();
    };

    auto showOnboarding = [&](bool replay) {
        if (!onboardingDialog) {
            onboardingDialog = new OnboardingDialog(&onboardingController);
            onboardingDialog->setIcon(appIcon);
            auto *settings = echoflow::EchoFlowSettings::instance()->dsettings();
            auto modelOption = settings ? settings->option(QStringLiteral("basic.model.model_name")) : nullptr;
            auto shortcutOption = settings ? settings->option(QStringLiteral("basic.interaction.keyboard_hold")) : nullptr;
            if (modelOption) modelSetupAdapter.setSelectedModelId(modelOption->value().toString());
            onboardingDialog->setInitialHoldShortcut(
                shortcutOption ? shortcutOption->value().toString() : QStringLiteral("right_alt"));
            auto handsFreeOption = settings ? settings->option(QStringLiteral("basic.interaction.keyboard_hands_free")) : nullptr;
            onboardingDialog->setHandsFreeShortcut(
                handsFreeOption ? handsFreeOption->value().toString() : QStringLiteral("none"));
            QObject::connect(onboardingDialog, &OnboardingDialog::voiceTestStartRequested,
                             &app, [wakeupPath] { sendControlCommand(wakeupPath, "START"); });
            QObject::connect(onboardingDialog, &OnboardingDialog::voiceTestStopRequested,
                             &app, [wakeupPath] { sendControlCommand(wakeupPath, "STOP"); });
            QObject::connect(onboardingDialog, &OnboardingDialog::modelSelectionChanged,
                             &app, [modelOption](const QString &id) {
                if (modelOption) modelOption->setValue(id);
                echoflow::EchoFlowSettings::instance()->sync();
            });
            QObject::connect(onboardingDialog, &OnboardingDialog::shortcutSelectionChanged,
                             &app, [shortcutOption](const QString &id) {
                if (shortcutOption) shortcutOption->setValue(id);
                echoflow::EchoFlowSettings::instance()->sync();
            });
            QObject::connect(
                onboardingDialog,
                &OnboardingDialog::finishedAndSettingsRequested,
                &app, [&] {
                    if (onboardingDialog) onboardingDialog->close();
                });
        }
        if (replay) {
            onboardingDialog->showForReplay();
        } else {
            onboardingDialog->showForIncompleteSetup();
        }
    };

    activationHandler = [&] {
        if (onboardingState.isComplete()) {
            openSettings(0);
        } else {
            showOnboarding(false);
        }
    };
    guideHandler = [&] { showOnboarding(true); };

    QObject::connect(&server, &UiSocketServer::modelRequired, &app, [&] {
        if (!onboardingDialog || !onboardingDialog->isVisible()) {
            activationHandler();
        }
    });
    QObject::connect(&guideAction, &QAction::triggered, &app, guideHandler);
    QObject::connect(&smartPolishPrompt, &SmartPolishPromptController::settingsRequested,
                     &app, [&] { openSettings(1); });
    QObject::connect(&smartPolishPrompt, &SmartPolishPromptController::settingsChanged,
                     &app, [controlPath] { sendControlCommand(controlPath, "RELOAD_SETTINGS"); });
    auto maybeShowSmartPolishPrompt = [&] {
        if (onboardingState.isComplete() && controller.idle()
            && smartPolishPrompt.shouldShow() && !smartPolishWindow->isVisible()) {
            QTimer::singleShot(1200, &app,
                               [smartPolishWindow, promptPlacement, &smartPolishPrompt,
                                &controller, &voiceScreen] {
                if (!controller.idle() || !smartPolishPrompt.shouldShow()) return;

                QScreen *screen = voiceScreen ? voiceScreen.data()
                                              : QGuiApplication::primaryScreen();
                if (screen) promptPlacement->setScreen(screen);
                smartPolishWindow->setVisible(true);
                smartPolishWindow->raise();
                smartPolishWindow->requestActivate();
            });
        }
    };
    QObject::connect(&controller, &CapsuleController::recognitionProcessingFinished,
                     &app, maybeShowSmartPolishPrompt);
    QObject::connect(&app, &QCoreApplication::aboutToQuit, &app, [&] {
        shuttingDown = true;
        disconnectThemeSignals();
        delete settingsDialog.data();
        settingsDialog = nullptr;
        delete onboardingDialog.data();
        onboardingDialog = nullptr;
    });

    qCInfo(echoFlowUiLog) << "UI host started; platform=" << QGuiApplication::platformName()
                          << ", socket=" << defaultUiSocketPath();
    QObject::connect(&app, &QCoreApplication::aboutToQuit, &app, [] {
        qCInfo(echoFlowUiLog) << "UI host shutting down";
    });

    uiReady = true;
    if (pendingGuide) {
        pendingGuide = false;
        QTimer::singleShot(0, &app, guideHandler);
    } else if (pendingActivation) {
        pendingActivation = false;
        QTimer::singleShot(0, &app, activationHandler);
    }
    return app.exec();
}

#include "main.moc"
