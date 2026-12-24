// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "echoflowdockplugin.h"

#include "common/FeatureState.h"

#include <QDir>
#include <QDebug>
#include <QDBusConnection>
#include <QDBusConnectionInterface>
#include <QDBusReply>
#include <QDBusMessage>
#include <QDBusArgument>
#include <QTimer>
#include <QIcon>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLabel>
#include <QJsonParseError>
#include <QVariant>

namespace {
constexpr auto kItemKey = "deepin-echoflow";
}

EchoFlowDockPlugin::EchoFlowDockPlugin(QObject *parent) : QObject(parent) {}

const QString EchoFlowDockPlugin::pluginName() const
{
    return QStringLiteral("deepin-echoflow");
}

const QString EchoFlowDockPlugin::pluginDisplayName() const
{
    return tr("EchoFlow");
}

void EchoFlowDockPlugin::init(PluginProxyInterface *proxyInter)
{
    m_proxyInter = proxyInter;
    auto bus = QDBusConnection::sessionBus();
    if (!bus.connect(QStringLiteral("org.deepin.dde.Dock1"),
                     QStringLiteral("/org/deepin/dde/Dock1"),
                     QStringLiteral("org.deepin.dde.Dock1"),
                     QStringLiteral("pluginVisibleChanged"), this,
                     SLOT(dockVisibilityChanged(QString,bool)))
        || !bus.connect(QStringLiteral("org.deepin.dde.Dock1"),
                        QStringLiteral("/org/deepin/dde/Dock1"),
                        QStringLiteral("org.deepin.dde.Dock1"),
                        QStringLiteral("pluginsChanged"), this,
                        SLOT(syncDockVisibility()))) {
        qWarning() << "EchoFlow Dock: could not subscribe to Dock visibility changes";
    }
    // Keep hidden items registered so Dock can show them again.
    m_proxyInter->itemAdded(this, QString::fromLatin1(kItemKey));
    QTimer::singleShot(0, this, &EchoFlowDockPlugin::syncDockVisibility);
}

QWidget *EchoFlowDockPlugin::itemWidget(const QString &itemKey)
{
    if (itemKey != QLatin1String(kItemKey)) {
        return nullptr;
    }
    if (!item_) {
        item_ = new QLabel;
        item_->setObjectName(QStringLiteral("deepin-echoflow-dock-item"));
        item_->setAlignment(Qt::AlignCenter);
        item_->setToolTip(tr("EchoFlow"));
        item_->setFixedSize(Dock::DOCK_PLUGIN_ITEM_FIXED_SIZE);
        item_->setPixmap(icon(Dock::IconType_None, Dock::ThemeType_None)
                             .pixmap(Dock::DOCK_PLUGIN_ITEM_FIXED_SIZE));
    }
    return item_;
}

QIcon EchoFlowDockPlugin::icon(Dock::IconType iconType, Dock::ThemeType themeType) const
{
    Q_UNUSED(iconType)
    Q_UNUSED(themeType)
    return QIcon::fromTheme(QStringLiteral("deepin-echoflow"));
}

const QString EchoFlowDockPlugin::itemCommand(const QString &itemKey)
{
    Q_UNUSED(itemKey)
    return QStringLiteral(
        "dbus-send --session --type=method_call "
        "--dest=org.deepin.EchoFlow.UI /org/deepin/EchoFlow/UI "
        "org.deepin.EchoFlow.UI.Activate");
}

const QString EchoFlowDockPlugin::itemContextMenu(const QString &itemKey)
{
    Q_UNUSED(itemKey)
    if (!contextMenuJson_.isEmpty()) {
        return contextMenuJson_;
    }

    auto bus = QDBusConnection::sessionBus();
    if (bus.isConnected()) {
        const auto request = QDBusMessage::createMethodCall(
            QStringLiteral("org.deepin.EchoFlow.UI"),
            QStringLiteral("/org/deepin/EchoFlow/UI"),
            QStringLiteral("org.deepin.EchoFlow.UI"),
            QStringLiteral("DockMenu"));
        const auto response = bus.call(request, QDBus::Block, 1200);
        if (response.type() == QDBusMessage::ReplyMessage && !response.arguments().isEmpty()) {
            const QByteArray json = response.arguments().constFirst().toString().toUtf8();
            QJsonParseError parseError;
            const auto document = QJsonDocument::fromJson(json, &parseError);
            const auto items = document.object().value(QStringLiteral("items")).toArray();
            if (parseError.error == QJsonParseError::NoError && items.size() == 2) {
                contextMenuJson_ = QString::fromUtf8(json);
                return contextMenuJson_;
            }
        }
    }

    qWarning() << "EchoFlow Dock: UI did not provide a localized context menu";
    return QStringLiteral("{\"items\":[]}");
}

void EchoFlowDockPlugin::invokedMenuItem(const QString &itemKey, const QString &menuId,
                                         bool checked)
{
    Q_UNUSED(itemKey)
    Q_UNUSED(checked)
    if (menuId == QLatin1String("settings")) {
        callUiMethod(QStringLiteral("Activate"), true);
    } else if (menuId == QLatin1String("guide")) {
        callUiMethod(QStringLiteral("ShowGuide"), true);
    }
}

bool EchoFlowDockPlugin::pluginIsAllowDisable()
{
    return true;
}

bool EchoFlowDockPlugin::pluginIsDisable()
{
    // Dock owns item visibility independently of the loaded module.
    return false;
}

void EchoFlowDockPlugin::pluginStateSwitched()
{
    QTimer::singleShot(0, this, &EchoFlowDockPlugin::syncDockVisibility);
}

void EchoFlowDockPlugin::dockVisibilityChanged(const QString &itemKey, bool visible)
{
    if (itemKey == QLatin1String(kItemKey)) {
        applyFeatureEnabled(visible);
    }
}

void EchoFlowDockPlugin::applyFeatureEnabled(bool enabled)
{
    if (enabled_ && *enabled_ == enabled) {
        return;
    }
    if (!writeFeatureState(enabled)) {
        qWarning() << "EchoFlow Dock: cannot persist feature state";
        return;
    }
    enabled_ = enabled;
    if (enabled) {
        startBackend();
        startUi();
    } else {
        stopUi();
    }
}

bool EchoFlowDockPlugin::readDockVisibility(bool *visible) const
{
    auto bus = QDBusConnection::sessionBus();
    if (!bus.isConnected()) {
        return false;
    }
    const auto message = QDBusMessage::createMethodCall(
        QStringLiteral("org.deepin.dde.Dock1"),
        QStringLiteral("/org/deepin/dde/Dock1"),
        QStringLiteral("org.deepin.dde.Dock1"),
        QStringLiteral("plugins"));
    const auto response = bus.call(message, QDBus::Block, 500);
    if (response.type() != QDBusMessage::ReplyMessage || response.arguments().isEmpty()) {
        return false;
    }
    if (response.signature() != QLatin1String("a(sssssb)")) {
        qWarning() << "EchoFlow Dock: unexpected plugins reply signature" << response.signature();
        return false;
    }
    // const selects the demarshalling overloads of begin/endStructure().
    const auto items = response.arguments().constFirst().value<QDBusArgument>();
    QString name;
    QString displayName;
    QString itemKey;
    QString settingKey;
    QString icon;
    bool itemVisible = false;
    bool found = false;
    items.beginArray();
    while (!items.atEnd()) {
        items.beginStructure();
        items >> name >> displayName >> itemKey >> settingKey >> icon >> itemVisible;
        items.endStructure();
        if (itemKey == QLatin1String(kItemKey)) {
            *visible = itemVisible;
            found = true;
        }
    }
    items.endArray();
    return found;
}

void EchoFlowDockPlugin::syncDockVisibility()
{
    bool visible = false;
    if (readDockVisibility(&visible)) {
        applyFeatureEnabled(visible);
    }
}

bool EchoFlowDockPlugin::writeFeatureState(bool enabled) const
{
    const auto path = echoflow::featureStatePath();
    if (!QDir().mkpath(QString::fromStdString(path.parent_path().string()))) {
        return false;
    }
    QSaveFile file(QString::fromStdString(path.string()));
    if (!file.open(QIODevice::WriteOnly)) {
        return false;
    }
    const QByteArray state = enabled ? QByteArrayLiteral("1\n") : QByteArrayLiteral("0\n");
    return file.write(state) == state.size() && file.commit();
}


bool EchoFlowDockPlugin::callUiMethod(const QString &method, bool activateService) const
{
    auto bus = QDBusConnection::sessionBus();
    if (!bus.isConnected()) {
        qWarning() << "EchoFlow Dock: session bus is unavailable for" << method;
        return false;
    }
    if (!activateService) {
        const QDBusReply<bool> registered = bus.interface()->isServiceRegistered(
            QStringLiteral("org.deepin.EchoFlow.UI"));
        if (!registered.isValid() || !registered.value()) {
            return true;
        }
    }
    const auto message = QDBusMessage::createMethodCall(
        QStringLiteral("org.deepin.EchoFlow.UI"),
        QStringLiteral("/org/deepin/EchoFlow/UI"),
        QStringLiteral("org.deepin.EchoFlow.UI"), method);
    bus.asyncCall(message, 2500);
    return true;
}

void EchoFlowDockPlugin::startBackend() const
{
    auto bus = QDBusConnection::sessionBus();
    if (!bus.isConnected()) {
        qWarning() << "EchoFlow Dock: session bus is unavailable for backend activation";
        return;
    }
    const auto message = QDBusMessage::createMethodCall(
        QStringLiteral("org.freedesktop.systemd1"),
        QStringLiteral("/org/freedesktop/systemd1"),
        QStringLiteral("org.freedesktop.systemd1.Manager"),
        QStringLiteral("StartUnit"));
    auto request = message;
    request << QStringLiteral("deepin-echoflow.socket") << QStringLiteral("replace");
    bus.asyncCall(request, 2500);
}

void EchoFlowDockPlugin::startUi() const
{
    callUiMethod(QStringLiteral("EnsureRunning"), true);
}

void EchoFlowDockPlugin::stopUi() const
{
    callUiMethod(QStringLiteral("Quit"), false);
}

void EchoFlowDockPlugin::refreshIcon(const QString &itemKey)
{
    if (itemKey == QLatin1String(kItemKey) && item_) {
        item_->setPixmap(icon(Dock::IconType_None, Dock::ThemeType_None)
                             .pixmap(Dock::DOCK_PLUGIN_ITEM_FIXED_SIZE));
    }
}
