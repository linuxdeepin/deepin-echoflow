// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <QObject>

class QWindow;

namespace echoflow {

class ShortcutCaptureGuard : public QObject {
    Q_OBJECT
public:
    enum class StartResult { Failed, Pending, Active };
    using QObject::QObject;
    ~ShortcutCaptureGuard() override = default;
    virtual StartResult start(QWindow *window) = 0;
    virtual void stop() = 0;

signals:
    void activated();
    void lost();
};

ShortcutCaptureGuard *createShortcutCaptureGuard(QObject *parent);

} // namespace echoflow
