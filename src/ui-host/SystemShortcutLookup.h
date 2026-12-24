// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "VoiceShortcuts.h"

#include <QObject>
#include <QString>
#include <QStringList>
#include <functional>

namespace echoflow {

struct SystemShortcutResult {
    bool success = false;
    QString name;
    bool unavailable = false;
};

using SystemShortcutCallback = std::function<void(SystemShortcutResult)>;
using SystemShortcutQuery = std::function<void(const QString &, QObject *, SystemShortcutCallback)>;

QStringList systemShortcutAccelerators(VoiceShortcut shortcut);
void querySystemShortcut(const QString &accelerator, QObject *context, SystemShortcutCallback callback);
void queryShortcutOnService(const QString &service, const QString &accelerator,
                            QObject *context, SystemShortcutCallback callback);

} // namespace echoflow
