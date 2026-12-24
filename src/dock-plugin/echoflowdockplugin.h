// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef ECHOFLOW_DOCK_PLUGIN_H
#define ECHOFLOW_DOCK_PLUGIN_H

#include <dde-dock/pluginsiteminterface_v2.h>

#include <QIcon>
#include <QLabel>
#include <QObject>
#include <QPointer>

#include <optional>

class EchoFlowDockPlugin final : public QObject, public PluginsItemInterfaceV2 {
    Q_OBJECT
    Q_INTERFACES(PluginsItemInterfaceV2)
    Q_PLUGIN_METADATA(IID ModuleInterface_iid_V2 FILE "deepin-echoflow-dock.json")
public:
    explicit EchoFlowDockPlugin(QObject *parent = nullptr);

    const QString pluginName() const override;
    const QString pluginDisplayName() const override;
    void init(PluginProxyInterface *proxyInter) override;
    QWidget *itemWidget(const QString &itemKey) override;
    QIcon icon(Dock::IconType iconType, Dock::ThemeType themeType) const override;
    const QString itemCommand(const QString &itemKey) override;
    const QString itemContextMenu(const QString &itemKey) override;
    void invokedMenuItem(const QString &itemKey, const QString &menuId,
                         bool checked) override;
    bool pluginIsAllowDisable() override;
    bool pluginIsDisable() override;
    void pluginStateSwitched() override;
    void refreshIcon(const QString &itemKey) override;

private slots:
    void dockVisibilityChanged(const QString &itemKey, bool visible);
    void syncDockVisibility();

private:
    void applyFeatureEnabled(bool enabled);
    void startBackend() const;
    bool readDockVisibility(bool *visible) const;
    bool writeFeatureState(bool enabled) const;
    bool callUiMethod(const QString &method, bool activateService) const;
    void startUi() const;
    void stopUi() const;

    QPointer<QLabel> item_;
    QString contextMenuJson_;
    std::optional<bool> enabled_;
};

#endif
