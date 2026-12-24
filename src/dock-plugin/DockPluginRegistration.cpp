// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "DockPluginRegistration.h"

namespace echoflow {
namespace {
constexpr auto kPluginFileName = "libdeepin-echoflow-dock.so";
}

QStringList updateSubprojectTrayPlugins(QStringList plugins, bool registered)
{
    const auto pluginName = QString::fromLatin1(kPluginFileName);
    if (registered && plugins.contains(pluginName)) {
        return plugins;
    }
    plugins.removeAll(pluginName);
    if (registered) {
        plugins.append(pluginName);
    }
    return plugins;
}

} // namespace echoflow
