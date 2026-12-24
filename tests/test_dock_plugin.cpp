// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "dock-plugin/echoflowdockplugin.h"
#include "common/FeatureState.h"
#include "ui-host/UiDbusAdaptor.h"
#include "ui-host/DockItemVisibility.h"
#include "dock-plugin/DockPluginRegistration.h"

#include <QApplication>
#include <QDBusArgument>
#include <QDBusConnectionInterface>
#include <QDBusInterface>
#include <QDBusMetaType>
#include <QDBusObjectPath>
#include <QDBusReply>
#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <QTemporaryDir>
#include <QtTest>

struct DockItem {
    QString name;
    QString displayName;
    QString itemKey;
    QString settingKey;
    QString icon;
    bool visible = false;
};
using DockItems = QList<DockItem>;
Q_DECLARE_METATYPE(DockItem)
Q_DECLARE_METATYPE(DockItems)

QDBusArgument &operator<<(QDBusArgument &argument, const DockItem &item)
{
    argument.beginStructure();
    argument << item.name << item.displayName << item.itemKey << item.settingKey
             << item.icon << item.visible;
    argument.endStructure();
    return argument;
}

const QDBusArgument &operator>>(const QDBusArgument &argument, DockItem &item)
{
    argument.beginStructure();
    argument >> item.name >> item.displayName >> item.itemKey >> item.settingKey
             >> item.icon >> item.visible;
    argument.endStructure();
    return argument;
}

class MockDock final : public QObject {
    Q_OBJECT
    Q_CLASSINFO("D-Bus Interface", "org.deepin.dde.Dock1")
public slots:
    DockItems plugins() const
    {
        return {{QStringLiteral("unrelated"), {}, QStringLiteral("unrelated"), {}, {}, true},
                {QStringLiteral("deepin-echoflow"), QStringLiteral("EchoFlow"),
                 QStringLiteral("deepin-echoflow"), QStringLiteral("Dock_Quick_Plugins"),
                 {}, visible_},
                {QStringLiteral("last"), {}, QStringLiteral("last"), {}, {}, false}};
    }

    void SetVisible(bool visible)
    {
        setItemOnDock(QStringLiteral("Dock_Quick_Plugins"),
                      QStringLiteral("deepin-echoflow"), visible);
    }

    void setItemOnDock(const QString &settingKey, const QString &itemKey, bool visible)
    {
        lastSettingKey_ = settingKey;
        lastItemKey_ = itemKey;
        visible_ = visible;
        emit pluginVisibleChanged(itemKey, visible);
    }

    QString LastSettingKey() const { return lastSettingKey_; }
    QString LastItemKey() const { return lastItemKey_; }
    bool Visible() const { return visible_; }

signals:
    void pluginVisibleChanged(const QString &itemKey, bool visible);

private:
    QString lastSettingKey_;
    QString lastItemKey_;
    bool visible_ = false;
};

class MockUi final : public QObject {
    Q_OBJECT
    Q_CLASSINFO("D-Bus Interface", "org.deepin.EchoFlow.UI")
public slots:
    void EnsureRunning() { calls_.append(QStringLiteral("EnsureRunning")); }
    void Activate() { calls_.append(QStringLiteral("Activate")); }
    void ShowGuide() { calls_.append(QStringLiteral("ShowGuide")); }
    QString DockMenu() const
    {
        QObject endpoint;
        UiDbusAdaptor adaptor(&endpoint);
        return adaptor.DockMenu();
    }
    void Quit() { calls_.append(QStringLiteral("Quit")); }
    void Reset() { calls_.clear(); }
    QStringList Calls() const { return calls_; }

private:
    QStringList calls_;
};


class MockSystemd final : public QObject {
    Q_OBJECT
    Q_CLASSINFO("D-Bus Interface", "org.freedesktop.systemd1.Manager")
public slots:
    QDBusObjectPath StartUnit(const QString &unit, const QString &mode)
    {
        starts_.append(unit + QLatin1Char(':') + mode);
        return QDBusObjectPath(QStringLiteral("/org/freedesktop/systemd1/job/1"));
    }
    QStringList Starts() const { return starts_; }
    void Reset() { starts_.clear(); }

private:
    QStringList starts_;
};

class FakeProxy final : public PluginProxyInterface {
public:
    void itemAdded(PluginsItemInterface *, const QString &) override { ++added; }
    void itemRemoved(PluginsItemInterface *, const QString &) override { ++removed; }
    void itemUpdate(PluginsItemInterface *, const QString &) override {}
    void requestWindowAutoHide(PluginsItemInterface *, const QString &, bool) override {}
    void requestRefreshWindowVisible(PluginsItemInterface *, const QString &) override {}
    void requestSetAppletVisible(PluginsItemInterface *, const QString &, bool) override {}
    void saveValue(PluginsItemInterface *, const QString &, const QVariant &) override { ++saved; }
    const QVariant getValue(PluginsItemInterface *, const QString &, const QVariant &) override
    {
        // A previous version may have persisted disabled=true.
        return true;
    }
    void removeValue(PluginsItemInterface *, const QStringList &) override {}

    int added = 0;
    int removed = 0;
    int saved = 0;
};

class TestDockPlugin final : public QObject {
    Q_OBJECT
private slots:
    void initTestCase()
    {
        QVERIFY(config_.isValid());
        qputenv("XDG_CONFIG_HOME", config_.path().toUtf8());
        server_.start(QCoreApplication::applicationFilePath(), {QStringLiteral("--mock-dock")});
        QVERIFY(server_.waitForStarted());
        QTRY_VERIFY(QDBusConnection::sessionBus().interface()
                        ->isServiceRegistered(QStringLiteral("org.deepin.EchoFlow.UI")).value());
    }

    void cleanupTestCase()
    {
        server_.terminate();
        QVERIFY(server_.waitForFinished());
    }

    void initialVisibility_data()
    {
        QTest::addColumn<bool>("visible");
        QTest::newRow("hidden") << false;
        QTest::newRow("shown") << true;
    }

    void initialVisibility()
    {
        QFETCH(bool, visible);
        QVERIFY(setVisible(visible));
        QDBusInterface ui(QStringLiteral("org.deepin.EchoFlow.UI"),
                          QStringLiteral("/org/deepin/EchoFlow/UI"),
                          QStringLiteral("org.deepin.EchoFlow.UI"));
        QVERIFY(ui.call(QStringLiteral("Reset")).type() == QDBusMessage::ReplyMessage);
        QDBusInterface systemd(QStringLiteral("org.freedesktop.systemd1"),
                               QStringLiteral("/org/freedesktop/systemd1"),
                               QStringLiteral("org.freedesktop.systemd1.Manager"));
        QVERIFY(systemd.call(QStringLiteral("Reset")).type() == QDBusMessage::ReplyMessage);
        const auto path = QString::fromStdString(echoflow::featureStatePath().string());
        QVERIFY(QDir().mkpath(QFileInfo(path).absolutePath()));
        QFile state(path);
        QVERIFY(state.open(QIODevice::WriteOnly));
        QCOMPARE(state.write(visible ? "0\n" : "1\n"), qint64(2));
        state.close();

        FakeProxy proxy;
        EchoFlowDockPlugin plugin;
        plugin.init(&proxy);
        // Reads the real a(sssssb) reply through the same QtDBus path as loader.
        QTRY_COMPARE(echoflow::isFeatureEnabled(), visible);
        QTRY_COMPARE(uiCalls(), QStringList{visible ? QStringLiteral("EnsureRunning") : QStringLiteral("Quit")});
        QCOMPARE(proxy.added, 1);
        QCOMPARE(proxy.removed, 0);
        QCOMPARE(proxy.saved, 0);
        QVERIFY(!plugin.pluginIsDisable());
        if (visible) {
            QTRY_COMPARE(systemd.call(QStringLiteral("Starts")).arguments().value(0).toStringList(),
                         QStringList{QStringLiteral("deepin-echoflow.socket:replace")});
        } else {
            QCOMPARE(systemd.call(QStringLiteral("Starts")).arguments().value(0).toStringList(),
                     QStringList{});
        }

        QVERIFY(setVisible(!visible));
        QTRY_COMPARE(echoflow::isFeatureEnabled(), !visible);
        QTRY_COMPARE(uiCalls().size(), 2);
        QCOMPARE(uiCalls().last(), visible ? QStringLiteral("Quit") : QStringLiteral("EnsureRunning"));
        QVERIFY(setVisible(visible));
        QTRY_COMPARE(echoflow::isFeatureEnabled(), visible);
        QTRY_COMPARE(uiCalls().size(), 3);
        QCOMPARE(proxy.added, 1);
        QCOMPARE(proxy.removed, 0);
        QCOMPARE(proxy.saved, 0);
        QCOMPARE(systemd.call(QStringLiteral("Starts")).arguments().value(0).toStringList().size(),
                 visible ? 2 : 1);
    }

    void subprojectRegistrationIsIdempotentAndPreservesOtherPlugins()
    {
        const QStringList existing{QStringLiteral("libone.so"),
                                   QStringLiteral("libdeepin-echoflow-dock.so"),
                                   QStringLiteral("libtwo.so")};
        QCOMPARE(echoflow::updateSubprojectTrayPlugins(existing, true), existing);
        QCOMPARE(echoflow::updateSubprojectTrayPlugins(existing, false),
                 (QStringList{QStringLiteral("libone.so"), QStringLiteral("libtwo.so")}));
        QCOMPARE(echoflow::updateSubprojectTrayPlugins(
                     {QStringLiteral("libone.so")}, true),
                 (QStringList{QStringLiteral("libone.so"),
                              QStringLiteral("libdeepin-echoflow-dock.so")}));
        QCOMPARE(echoflow::updateSubprojectTrayPlugins({}, false), QStringList{});
    }

    void desktopActivationRequestsDockVisibility()
    {
        QVERIFY(setVisible(false));
        QDBusInterface dock(QStringLiteral("org.deepin.dde.Dock1"),
                            QStringLiteral("/org/deepin/dde/Dock1"),
                            QStringLiteral("org.deepin.dde.Dock1"));
        QString error;
        QVERIFY2(echoflow::showDockItem(&error), qPrintable(error));
        QTRY_VERIFY(dock.call(QStringLiteral("Visible")).arguments().value(0).toBool());
        QCOMPARE(dock.call(QStringLiteral("LastSettingKey")).arguments().value(0).toString(),
                 QStringLiteral("Dock_Quick_Plugins"));
        QCOMPARE(dock.call(QStringLiteral("LastItemKey")).arguments().value(0).toString(),
                 QStringLiteral("deepin-echoflow"));
    }

    void menuOnlyOpensWindowsAfterSelectingAnAction()
    {
        QDBusInterface ui(QStringLiteral("org.deepin.EchoFlow.UI"),
                          QStringLiteral("/org/deepin/EchoFlow/UI"),
                          QStringLiteral("org.deepin.EchoFlow.UI"));
        QVERIFY(ui.call(QStringLiteral("Reset")).type() == QDBusMessage::ReplyMessage);
        EchoFlowDockPlugin plugin;
        const QString itemKey = QStringLiteral("deepin-echoflow");
        const auto menu = plugin.itemContextMenu(itemKey);
        const auto items = QJsonDocument::fromJson(menu.toUtf8()).object()
                               .value(QStringLiteral("items")).toArray();
        QCOMPARE(items.size(), 2);
        QCOMPARE(items[0].toObject().value(QStringLiteral("itemId")).toString(),
                 QStringLiteral("guide"));
        QCOMPARE(items[1].toObject().value(QStringLiteral("itemId")).toString(),
                 QStringLiteral("settings"));
        QCOMPARE(plugin.itemContextMenu(itemKey), menu);
        QVERIFY(uiCalls().isEmpty());

        plugin.invokedMenuItem(itemKey, QStringLiteral("settings"), false);
        QTRY_COMPARE(uiCalls(), QStringList{QStringLiteral("Activate")});
        plugin.invokedMenuItem(itemKey, QStringLiteral("guide"), false);
        QTRY_COMPARE(uiCalls().size(), 2);
        QCOMPARE(uiCalls().last(), QStringLiteral("ShowGuide"));
        QVERIFY(plugin.itemCommand(itemKey).contains(QStringLiteral("org.deepin.EchoFlow.UI.Activate")));
    }

private:
    bool setVisible(bool visible)
    {
        QDBusInterface dock(QStringLiteral("org.deepin.dde.Dock1"),
                            QStringLiteral("/org/deepin/dde/Dock1"),
                            QStringLiteral("org.deepin.dde.Dock1"));
        return dock.call(QStringLiteral("SetVisible"), visible).type() == QDBusMessage::ReplyMessage;
    }

    QStringList uiCalls()
    {
        QDBusInterface ui(QStringLiteral("org.deepin.EchoFlow.UI"),
                          QStringLiteral("/org/deepin/EchoFlow/UI"),
                          QStringLiteral("org.deepin.EchoFlow.UI"));
        const QDBusReply<QStringList> reply = ui.call(QStringLiteral("Calls"));
        return reply.value();
    }

    QTemporaryDir config_;
    QProcess server_;
};

int main(int argc, char **argv)
{
    if (argc == 2 && QByteArray(argv[1]) == "--mock-dock") {
        QCoreApplication app(argc, argv);
        qDBusRegisterMetaType<DockItem>();
        qDBusRegisterMetaType<DockItems>();
        MockDock dock;
        MockUi ui;
        MockSystemd systemd;
        auto bus = QDBusConnection::sessionBus();
        if (!bus.registerService(QStringLiteral("org.deepin.dde.Dock1"))
            || !bus.registerObject(QStringLiteral("/org/deepin/dde/Dock1"), &dock,
                                   QDBusConnection::ExportAllSlots | QDBusConnection::ExportAllSignals)
            || !bus.registerObject(QStringLiteral("/org/deepin/EchoFlow/UI"), &ui,
                                   QDBusConnection::ExportAllSlots)
            || !bus.registerService(QStringLiteral("org.deepin.EchoFlow.UI"))
            || !bus.registerObject(QStringLiteral("/org/freedesktop/systemd1"), &systemd,
                                   QDBusConnection::ExportAllSlots)
            || !bus.registerService(QStringLiteral("org.freedesktop.systemd1"))) {
            return 1;
        }
        return app.exec();
    }
    QApplication app(argc, argv);
    TestDockPlugin test;
    return QTest::qExec(&test, argc, argv);
}

#include "test_dock_plugin.moc"
