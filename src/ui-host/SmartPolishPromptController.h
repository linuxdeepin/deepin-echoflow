// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <QObject>
#include <QString>

namespace Dtk::Core {
class DSettings;
}

class SmartPolishPromptController final : public QObject {
    Q_OBJECT
    Q_PROPERTY(bool modelInstalled READ modelInstalled NOTIFY modelAvailabilityChanged)
public:
    SmartPolishPromptController(Dtk::Core::DSettings *settings, QString statePath,
                                QObject *parent = nullptr);

    bool shouldShow() const;
    bool modelInstalled() const;

    Q_INVOKABLE void enablePolishing();
    Q_INVOKABLE void dontRemindAgain();

signals:
    void settingsChanged();
    void settingsRequested();
    void modelAvailabilityChanged();

private:
    Dtk::Core::DSettings *settings_;
    QString statePath_;
};
