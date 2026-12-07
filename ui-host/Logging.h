// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef ECHOFLOW_UI_LOGGING_H
#define ECHOFLOW_UI_LOGGING_H

#include <QObject>
#include <QLoggingCategory>
#include <QString>

inline Q_LOGGING_CATEGORY(echoFlowUiLog, "org.deepin.echoflow")

namespace Dtk::Core {
class DConfig;
}

class UiLogManager : public QObject {
    Q_OBJECT
public:
    explicit UiLogManager(QObject *parent = nullptr);

private:
    void applyRules(const QString &configRules = QString());

    QString environmentRules_;
    Dtk::Core::DConfig *config_ = nullptr;
};

#endif
