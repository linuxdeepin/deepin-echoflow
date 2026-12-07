// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "LoggingRules.h"

#include <QTest>

class LoggingRulesTest : public QObject {
    Q_OBJECT

private slots:
    void combinesEnvironmentAndConfigRulesInOverrideOrder();
    void keepsEnvironmentRulesWhenConfigIsEmpty();
    void returnsEmptyWhenNoRulesAreConfigured();
};

void LoggingRulesTest::combinesEnvironmentAndConfigRulesInOverrideOrder()
{
    QCOMPARE(echoflow::ui::composeLogRules(
                 QStringLiteral("org.deepin.echoflow*.debug=true;other.info=false"),
                 QStringLiteral("org.deepin.echoflow*.debug=false;org.deepin.echoflow*.warning=true")),
             QStringLiteral("org.deepin.echoflow*.debug=true\n"
                            "other.info=false\n"
                            "org.deepin.echoflow*.debug=false\n"
                            "org.deepin.echoflow*.warning=true"));
}

void LoggingRulesTest::keepsEnvironmentRulesWhenConfigIsEmpty()
{
    QCOMPARE(echoflow::ui::composeLogRules(QStringLiteral("category.debug=true"), QString()),
             QStringLiteral("category.debug=true"));
}

void LoggingRulesTest::returnsEmptyWhenNoRulesAreConfigured()
{
    QCOMPARE(echoflow::ui::composeLogRules(QString(), QString()), QString());
}

QTEST_APPLESS_MAIN(LoggingRulesTest)
#include "test_logging_rules.moc"
