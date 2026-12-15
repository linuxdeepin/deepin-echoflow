// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "SystemShortcutLookup.h"
#include "ShortcutCaptureGuard.h"

#include <QObject>
#include <QPointer>
#include <QTimer>
#include <QVariantList>
#include <QVariantMap>
#include <QWidget>

class QQuickWindow;

#include <map>

namespace Dtk::Core {
class DSettings;
}

namespace echoflow {
class ModelRowWidget;
class SettingsViewModel : public QObject {
    Q_OBJECT
public:
    SettingsViewModel(Dtk::Core::DSettings *settings, const QString &controlPath, QWidget *rowParent, QObject *parent = nullptr);
    ~SettingsViewModel() override;

    Q_INVOKABLE QVariant value(const QString &key) const;
    Q_INVOKABLE QString displayName(const QString &key) const;
    Q_INVOKABLE QVariantList choices(const QString &key) const;
    Q_INVOKABLE void setValue(const QString &key, const QVariant &value);
    Q_INVOKABLE bool beginShortcutCapture(const QString &key);
    Q_INVOKABLE void cancelShortcutCapture(const QString &key);
    Q_INVOKABLE bool shortcutCapturePreparing(const QString &key) const;
    Q_INVOKABLE void applyShortcutCapture(const QString &key, const QString &shortcutId);
    Q_INVOKABLE void chooseShortcut(const QString &key, const QString &shortcutId);
    Q_INVOKABLE bool chooseShortcutText(const QString &key, const QString &text);
    void applyCapturedShortcut(const QString &key, const QString &token, const QString &shortcutId);
    void setSystemShortcutQuery(SystemShortcutQuery query);
    void setShortcutCaptureGuard(ShortcutCaptureGuard *guard);
    Q_INVOKABLE QString shortcutLabel(const QString &shortcutId) const;
    Q_INVOKABLE void cancelShortcutConflict(const QString &key);
    Q_INVOKABLE void replaceShortcutConflict(const QString &key);
    Q_INVOKABLE QVariantList models(bool polish) const;
    Q_INVOKABLE QVariantMap modelInfo(const QString &id) const;
    Q_INVOKABLE void modelAction(const QString &id, const QString &action);
    Q_INVOKABLE void openUsageGuide();
    void setWindow(QQuickWindow *window);

    Q_INVOKABLE void closeWindow();
    Q_INVOKABLE void minimizeWindow();
    Q_INVOKABLE void toggleMaximizeWindow();
    Q_INVOKABLE void startWindowMove();

signals:
    void valuesChanged();
    void modelsChanged();
    void modelProgressChanged();
    void usageGuideRequested();
    void shortcutCaptureFinished(const QString &key, bool accepted, const QString &message);
    void shortcutConflict(const QString &key, const QString &shortcutId, const QString &otherKey);
    void shortcutConflictCleared(const QString &key);
    void shortcutCaptureReady(const QString &key);
    void shortcutCaptureUnavailable(const QString &key);
    void systemShortcutCheckStarted(const QString &key);
    void systemShortcutConflict(const QString &key, const QString &shortcutId, const QString &name);

private:
    void refreshModelChoices();
    bool activateShortcutCapture();
    void stopCaptureOnWindowFocusLoss();
    void checkSystemShortcut(const QString &key, const QString &shortcutId, const QString &replaceOtherKey = {});

    Dtk::Core::DSettings *settings_ = nullptr;
    QPointer<QQuickWindow> window_;
    QPointer<ShortcutCaptureGuard> captureGuard_;
    bool capturePreparing_ = false;
    QTimer *captureTimeout_ = nullptr;
    QString controlPath_;
    QString shortcutCapturePath_;
    QString activeShortcutCapture_;
    QString activeCaptureToken_;
    QByteArray activeCaptureRecord_;
    QString conflictKey_;
    QString conflictShortcut_;
    QString conflictOtherKey_;
    QString pendingSystemKey_;
    quint64 systemQueryGeneration_ = 0;
    SystemShortcutQuery systemShortcutQuery_ = querySystemShortcut;
    std::map<QString, ModelRowWidget *> modelRows_;
};
} // namespace echoflow
