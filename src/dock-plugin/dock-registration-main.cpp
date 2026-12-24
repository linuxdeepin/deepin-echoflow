// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "DockPluginRegistration.h"

#include <DConfig>

#include <QCoreApplication>
#include <QDebug>
#include <QStringList>
#include <QVariant>

namespace {
constexpr auto kConfigAppId = "org.deepin.dde.tray-loader";
constexpr auto kConfigName = "org.deepin.dde.dock.plugin.groups";
constexpr auto kGroupKey = "subprojectTrayPlugins";
}

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);
    if (argc != 2 || (QString::fromLocal8Bit(argv[1]) != QStringLiteral("--register")
                      && QString::fromLocal8Bit(argv[1]) != QStringLiteral("--unregister"))) {
        qCritical() << "Usage: deepin-echoflow-dock-registration --register|--unregister";
        return 2;
    }

    const bool shouldRegister = QString::fromLocal8Bit(argv[1]) == QStringLiteral("--register");
    auto config = Dtk::Core::DConfig::create(QString::fromLatin1(kConfigAppId),
                                             QString::fromLatin1(kConfigName));
    if (!config || !config->isValid() || config->isReadOnly(QString::fromLatin1(kGroupKey))) {
        qCritical() << "Cannot update the DDE tray-loader plugin group configuration";
        return 1;
    }

    const QStringList current = config->value(QString::fromLatin1(kGroupKey)).toStringList();
    const QStringList updated = echoflow::updateSubprojectTrayPlugins(current, shouldRegister);
    if (updated != current) {
        config->setValue(QString::fromLatin1(kGroupKey), updated);
        if (config->value(QString::fromLatin1(kGroupKey)).toStringList() != updated) {
            qCritical() << "DDE tray-loader did not persist the EchoFlow plugin registration";
            return 1;
        }
    }
    return 0;
}
