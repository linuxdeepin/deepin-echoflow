// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef ECHOFLOW_UI_DBUS_ADAPTOR_H
#define ECHOFLOW_UI_DBUS_ADAPTOR_H

#include <QDBusAbstractAdaptor>

class UiDbusAdaptor final : public QDBusAbstractAdaptor {
    Q_OBJECT
    Q_CLASSINFO("D-Bus Interface", "org.deepin.EchoFlow.UI")
public:
    explicit UiDbusAdaptor(QObject *parent);

public slots:
    void EnsureRunning();
    void Activate();
    void ShowGuide();
    void Quit();
    QString DockMenu() const;

signals:
    void activateRequested();
    void guideRequested();
    void quitRequested();
};

#endif
