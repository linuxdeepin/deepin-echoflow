// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/FeatureState.h"

#include <QFile>
#include <QDir>
#include <QFileInfo>
#include <QTemporaryDir>
#include <QtTest>

class FeatureStateTest : public QObject {
    Q_OBJECT
private slots:
    void missingStateDefaultsToEnabled();
    void readsDockToggleState();
};

void FeatureStateTest::missingStateDefaultsToEnabled()
{
    QTemporaryDir config;
    QVERIFY(config.isValid());
    qputenv("XDG_CONFIG_HOME", config.path().toUtf8());
    QVERIFY(echoflow::isFeatureEnabled());
}

void FeatureStateTest::readsDockToggleState()
{
    QTemporaryDir config;
    QVERIFY(config.isValid());
    qputenv("XDG_CONFIG_HOME", config.path().toUtf8());
    const auto path = QString::fromStdString(echoflow::featureStatePath().string());
    QVERIFY(QDir().mkpath(QFileInfo(path).absolutePath()));

    QFile state(path);
    QVERIFY(state.open(QIODevice::WriteOnly));
    QCOMPARE(state.write("0\n"), qint64(2));
    state.close();
    QVERIFY(!echoflow::isFeatureEnabled());

    QVERIFY(state.open(QIODevice::WriteOnly | QIODevice::Truncate));
    QCOMPARE(state.write("1\n"), qint64(2));
    state.close();
    QVERIFY(echoflow::isFeatureEnabled());
}

QTEST_GUILESS_MAIN(FeatureStateTest)
#include "test_feature_state.moc"
