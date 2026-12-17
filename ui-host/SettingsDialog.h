// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <QObject>

class QQuickItem;
class QQuickWindow;
class QQmlApplicationEngine;
class QWidget;

namespace Dtk::Core {
class DSettings;
}

namespace echoflow {

class SettingsViewModel;

class SettingsDialog : public QObject {
    Q_OBJECT
public:
    SettingsDialog(Dtk::Core::DSettings *settings, const QString &controlPath,
                   QObject *parent = nullptr);
    ~SettingsDialog() override;

    QQuickWindow *window() const { return window_; }
    void show();
    void setCurrentPage(int page);
    void raise();
    void activateWindow();
    void applyShortcutCapture(const QString &key, const QString &token, const QString &shortcutId);

signals:
    void usageGuideRequested();
    void closed();

private:
    QQmlApplicationEngine *engine_ = nullptr;
    QQuickWindow *window_ = nullptr;
    QWidget *rowHost_ = nullptr;
    SettingsViewModel *viewModel_ = nullptr;
    bool initiallyPlaced_ = false;
};

} // namespace echoflow
