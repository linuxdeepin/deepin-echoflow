// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef ECHOFLOW_UI_LOGGING_RULES_H
#define ECHOFLOW_UI_LOGGING_RULES_H

#include <QString>

namespace echoflow::ui {

inline QString composeLogRules(const QString &environmentRules,
                               const QString &configRules)
{
    QString rules = environmentRules;
    if (!configRules.trimmed().isEmpty()) {
        if (!rules.isEmpty() && !rules.endsWith(QLatin1Char(';'))
            && !rules.endsWith(QLatin1Char('\n'))) {
            rules.append(QLatin1Char('\n'));
        }
        rules.append(configRules);
    }
    rules.replace(QLatin1Char(';'), QLatin1Char('\n'));
    return rules;
}

} // namespace echoflow::ui

#endif // ECHOFLOW_UI_LOGGING_RULES_H
