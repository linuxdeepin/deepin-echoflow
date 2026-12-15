// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "SystemShortcutLookup.h"

#include <QDBusArgument>
#include <QDBusConnection>
#include <QDBusMessage>
#include <QDBusVirtualObject>
#include <QtTest>
#include <optional>

using namespace echoflow;

class FakeKeybinding : public QDBusVirtualObject {
public:
    QString introspect(const QString &) const override {
        return QStringLiteral("<interface name='org.deepin.dde.Keybinding1'>"
                              "<method name='LookupConflictShortcut'>"
                              "<arg type='s' direction='in'/><arg type='(sssasssbb)' direction='out'/>"
                              "</method></interface>");
    }
    bool handleMessage(const QDBusMessage &message, const QDBusConnection &connection) override {
        if (message.member() != QLatin1String("LookupConflictShortcut")) return false;
        const QString accelerator = message.arguments().value(0).toString();
        if (accelerator == QLatin1String("missing-method")) {
            connection.send(message.createErrorReply(QStringLiteral("org.freedesktop.DBus.Error.UnknownMethod"), QStringLiteral("not implemented")));
            return true;
        }
        if (accelerator == QLatin1String("failure")) {
            connection.send(message.createErrorReply(QStringLiteral("org.example.Failed"), QStringLiteral("failed")));
            return true;
        }
        if (accelerator == QLatin1String("malformed")) {
            connection.send(message.createReply(QStringLiteral("wrong type")));
            return true;
        }
        const bool conflict = accelerator == QLatin1String("<Control><Alt>A")
            || accelerator == QLatin1String("<Control><Alt>.");
        QDBusArgument argument;
        argument.beginStructure();
        argument << (conflict ? QStringLiteral("screenshot") : QString())
                 << (conflict ? QStringLiteral("Screenshot") : QString())
                 << QString() << QStringList{} << (conflict ? QStringLiteral("截图") : QString())
                 << QString() << false << true;
        argument.endStructure();
        connection.send(message.createReply(QVariant::fromValue(argument)));
        return true;
    }
};

class TestSystemShortcuts : public QObject {
    Q_OBJECT
private slots:
    void initTestCase();
    void cleanupTestCase();
    void acceleratorConversion();
    void dbusLookup();
private:
    FakeKeybinding service_;
    QString serviceName_;
};

void TestSystemShortcuts::initTestCase() {
    if (qEnvironmentVariableIsEmpty("DBUS_SESSION_BUS_ADDRESS")) QSKIP("Session D-Bus is unavailable");
    auto bus = QDBusConnection::sessionBus();
    if (!bus.isConnected()) QSKIP("Session D-Bus is unavailable");
    serviceName_ = QStringLiteral("org.deepin.EchoFlowTest.p%1").arg(QCoreApplication::applicationPid());
    QVERIFY(bus.registerService(serviceName_));
    QVERIFY(bus.registerVirtualObject(QStringLiteral("/org/deepin/dde/Keybinding1"), &service_));
}

void TestSystemShortcuts::cleanupTestCase() {
    if (!serviceName_.isEmpty()) {
        QDBusConnection::sessionBus().unregisterObject(QStringLiteral("/org/deepin/dde/Keybinding1"));
        QDBusConnection::sessionBus().unregisterService(serviceName_);
    }
}

void TestSystemShortcuts::acceleratorConversion() {
    QCOMPARE(systemShortcutAccelerators(makeVoiceShortcut(12, 'a')), QStringList{QStringLiteral("<Control><Alt>A")});
    QCOMPARE(systemShortcutAccelerators(makeVoiceShortcut(144, kFirstFunctionKey + 4)),
             QStringList{QStringLiteral("<Shift><Super>F5")});
    QCOMPARE(systemShortcutAccelerators(makeVoiceShortcut(0, kFirstFunctionKey)), QStringList{QStringLiteral("F1")});
    QCOMPARE(systemShortcutAccelerators(makeVoiceShortcut(16, '!')),
             (QStringList{QStringLiteral("<Shift>exclam"), QStringLiteral("<Shift>!")}));
    QCOMPARE(systemShortcutAccelerators(makeVoiceShortcut(3, '.')),
             (QStringList{QStringLiteral("<Control><Alt>period"), QStringLiteral("<Control><Alt>.")}));
    QCOMPARE(systemShortcutAccelerators(makeVoiceShortcut(16, ' ')), QStringList{QStringLiteral("<Shift>space")});
    QVERIFY(systemShortcutAccelerators(VoiceShortcut::None).isEmpty());
    QCOMPARE(systemShortcutAccelerators(VoiceShortcut::LeftSuper),
             (QStringList{QStringLiteral("Super_L"), QStringLiteral("Super_R")}));
    QCOMPARE(systemShortcutAccelerators(VoiceShortcut::RightSuper),
             (QStringList{QStringLiteral("Super_R"), QStringLiteral("Super_L")}));
    for (unsigned ctrl : {1u, 4u}) {
        for (unsigned alt : {2u, 8u}) {
            QCOMPARE(systemShortcutAccelerators(makeVoiceShortcut(ctrl | alt, 'a')),
                     QStringList{QStringLiteral("<Control><Alt>A")});
        }
    }
    for (unsigned shift : {16u, 32u}) {
        for (unsigned super : {64u, 128u}) {
            QCOMPARE(systemShortcutAccelerators(makeVoiceShortcut(shift | super, kFirstFunctionKey + 4)),
                     QStringList{QStringLiteral("<Shift><Super>F5")});
        }
    }
    const auto modifiers = systemShortcutAccelerators(makeVoiceShortcut(4u | 8u));
    QCOMPARE(modifiers, (QStringList{QStringLiteral("<Control>Alt_L"), QStringLiteral("<Control>Alt_R"),
                                      QStringLiteral("<Alt>Control_L"), QStringLiteral("<Alt>Control_R")}));
    const auto bothCtrls = systemShortcutAccelerators(makeVoiceShortcut(5));
    QCOMPARE(bothCtrls, (QStringList{QStringLiteral("Control_L"), QStringLiteral("Control_R")}));
}

void TestSystemShortcuts::dbusLookup() {
    auto check = [this](const QString &accelerator) {
        std::optional<SystemShortcutResult> result;
        queryShortcutOnService(serviceName_, accelerator, this, [&](SystemShortcutResult value) { result = std::move(value); });
        QTRY_VERIFY_WITH_TIMEOUT(result.has_value(), 3000);
        if (accelerator == QLatin1String("<Control><Alt>A")
            || accelerator == QLatin1String("<Control><Alt>.")) {
            QVERIFY(result->success);
            QCOMPARE(result->name, QStringLiteral("截图"));
        } else if (accelerator == QLatin1String("Control_L")) {
            QVERIFY(result->success);
            QVERIFY(result->name.isEmpty());
        } else {
            QVERIFY(!result->success);
            QCOMPARE(result->unavailable, accelerator == QLatin1String("missing-method"));
        }
    };
    check(QStringLiteral("<Control><Alt>A"));
    check(QStringLiteral("<Control><Alt>."));
    check(QStringLiteral("Control_L"));
    check(QStringLiteral("failure"));
    check(QStringLiteral("malformed"));
    check(QStringLiteral("missing-method"));
    std::optional<SystemShortcutResult> absent;
    queryShortcutOnService(serviceName_ + QStringLiteral(".Missing"), QStringLiteral("Control_L"), this,
                           [&](SystemShortcutResult result) { absent = result; });
    QTRY_VERIFY_WITH_TIMEOUT(absent.has_value(), 3000);
    QVERIFY(!absent->success);
    QVERIFY(absent->unavailable);
}

QTEST_GUILESS_MAIN(TestSystemShortcuts)
#include "test_system_shortcuts.moc"
