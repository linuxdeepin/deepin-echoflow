// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "DockItemVisibility.h"

#include <QDBusConnection>
#include <QDBusMessage>
#include <QDBusReply>

namespace echoflow {
namespace {
constexpr auto kDockService = "org.deepin.dde.Dock1";
constexpr auto kDockPath = "/org/deepin/dde/Dock1";
constexpr auto kDockInterface = "org.deepin.dde.Dock1";
constexpr auto kSettingKey = "Dock_Quick_Plugins";
constexpr auto kItemKey = "deepin-echoflow";
}

bool showDockItem(QString *error)
{
    auto bus = QDBusConnection::sessionBus();
    if (!bus.isConnected()) {
        if (error) {
            *error = QStringLiteral("session bus is unavailable");
        }
        return false;
    }

    auto request = QDBusMessage::createMethodCall(
        QString::fromLatin1(kDockService), QString::fromLatin1(kDockPath),
        QString::fromLatin1(kDockInterface), QStringLiteral("setItemOnDock"));
    request << QString::fromLatin1(kSettingKey) << QString::fromLatin1(kItemKey) << true;
    const auto response = bus.call(request, QDBus::Block, 1500);
    if (response.type() != QDBusMessage::ReplyMessage) {
        if (error) {
            *error = response.errorMessage().isEmpty()
                ? QStringLiteral("Dock did not acknowledge showing the EchoFlow item")
                : response.errorMessage();
        }
        return false;
    }
    return true;
}

} // namespace echoflow
