// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "UiDbusAdaptor.h"

#include <QSignalSpy>
#include <QJsonDocument>
#include <QJsonArray>
#include <QJsonObject>
#include <QtTest>

class TestUiDbusAdaptor final : public QObject {
    Q_OBJECT
private slots:
    void residentRequestsDoNotOpenWindows();
    void dispatchesDockActions();
    void returnsLocalizedDockMenuInDisplayOrder();
};

void TestUiDbusAdaptor::residentRequestsDoNotOpenWindows()
{
    QObject endpoint;
    UiDbusAdaptor adaptor(&endpoint);
    QSignalSpy activateSpy(&adaptor, &UiDbusAdaptor::activateRequested);
    QSignalSpy guideSpy(&adaptor, &UiDbusAdaptor::guideRequested);
    QSignalSpy quitSpy(&adaptor, &UiDbusAdaptor::quitRequested);

    QVERIFY(QMetaObject::invokeMethod(&adaptor, "EnsureRunning", Qt::DirectConnection));
    QVERIFY(!adaptor.DockMenu().isEmpty());
    QCOMPARE(activateSpy.count(), 0);
    QCOMPARE(guideSpy.count(), 0);
    QCOMPARE(quitSpy.count(), 0);
}

void TestUiDbusAdaptor::dispatchesDockActions()
{
    QObject endpoint;
    UiDbusAdaptor adaptor(&endpoint);
    QSignalSpy activateSpy(&adaptor, &UiDbusAdaptor::activateRequested);
    QSignalSpy guideSpy(&adaptor, &UiDbusAdaptor::guideRequested);
    QSignalSpy quitSpy(&adaptor, &UiDbusAdaptor::quitRequested);

    QVERIFY(QMetaObject::invokeMethod(&adaptor, "Activate", Qt::DirectConnection));
    QVERIFY(QMetaObject::invokeMethod(&adaptor, "ShowGuide", Qt::DirectConnection));
    QVERIFY(QMetaObject::invokeMethod(&adaptor, "Quit", Qt::DirectConnection));

    QCOMPARE(activateSpy.count(), 1);
    QCOMPARE(guideSpy.count(), 1);
    QCOMPARE(quitSpy.count(), 1);
}

QTEST_GUILESS_MAIN(TestUiDbusAdaptor)
#include "test_ui_dbus_adaptor.moc"

void TestUiDbusAdaptor::returnsLocalizedDockMenuInDisplayOrder()
{
    QObject endpoint;
    UiDbusAdaptor adaptor(&endpoint);
    const auto document = QJsonDocument::fromJson(adaptor.DockMenu().toUtf8());
    QVERIFY(document.isObject());
    const auto items = document.object().value(QStringLiteral("items")).toArray();
    QCOMPARE(items.size(), 2);
    QCOMPARE(items.at(0).toObject().value(QStringLiteral("itemId")).toString(),
             QStringLiteral("guide"));
    QCOMPARE(items.at(1).toObject().value(QStringLiteral("itemId")).toString(),
             QStringLiteral("settings"));
}
