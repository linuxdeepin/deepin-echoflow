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
    void setFeatureEnabledWritesState();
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


void FeatureStateTest::setFeatureEnabledWritesState()
{
    QTemporaryDir config;
    QVERIFY(config.isValid());
    qputenv("XDG_CONFIG_HOME", config.path().toUtf8());

    // setFeatureEnabled(true) should create parent dirs and write "1"
    QVERIFY(echoflow::setFeatureEnabled(true));
    QVERIFY(echoflow::isFeatureEnabled());

    // Verify file content is "1"
    const auto path = QString::fromStdString(echoflow::featureStatePath().string());
    QFile f1(path);
    QVERIFY(f1.open(QIODevice::ReadOnly | QIODevice::Text));
    QCOMPARE(QString::fromUtf8(f1.readAll()), QStringLiteral("1\n"));
    f1.close();

    // setFeatureEnabled(false) should overwrite to "0"
    QVERIFY(echoflow::setFeatureEnabled(false));
    QVERIFY(!echoflow::isFeatureEnabled());

    QFile f2(path);
    QVERIFY(f2.open(QIODevice::ReadOnly | QIODevice::Text));
    QCOMPARE(QString::fromUtf8(f2.readAll()), QStringLiteral("0\n"));
    f2.close();
}

QTEST_GUILESS_MAIN(FeatureStateTest)
#include "test_feature_state.moc"
