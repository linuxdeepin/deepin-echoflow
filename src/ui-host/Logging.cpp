// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "Logging.h"
#include "LoggingRules.h"

#include <DConfig>

#include <QLoggingCategory>

UiLogManager::UiLogManager(QObject *parent)
    : QObject(parent)
{
    // Preserve caller-provided rules, but take ownership of filtering so the
    // DConfig rules can be applied and changed dynamically afterward.
    environmentRules_ = QString::fromLocal8Bit(qgetenv("QT_LOGGING_RULES"));
    qunsetenv("QT_LOGGING_RULES");

    config_ = Dtk::Core::DConfig::create(
        QStringLiteral("org.deepin.echoflow"), QStringLiteral("org.deepin.echoflow"),
        QString(), this);
    if (config_ && config_->isValid()) {
        connect(config_, &Dtk::Core::DConfig::valueChanged, this, [this](const QString &key) {
            if (key == QStringLiteral("log_rules")) {
                applyRules(config_->value(key).toString());
            }
        });
        applyRules(config_->value(QStringLiteral("log_rules")).toString());
        qCDebug(echoFlowUiLog) << "Loaded dynamic log rules from DConfig";
        return;
    }

    applyRules();
    qCWarning(echoFlowUiLog) << "DConfig log_rules unavailable; using QT_LOGGING_RULES only";
}

void UiLogManager::applyRules(const QString &configRules)
{
    QLoggingCategory::setFilterRules(
        echoflow::ui::composeLogRules(environmentRules_, configRules));
    qCDebug(echoFlowUiLog) << "Applied Qt logging rules";
}
