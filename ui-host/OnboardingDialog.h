// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <QQuickView>
#include <QString>

class OnboardingSetupController;

class OnboardingDialog final : public QQuickView {
    Q_OBJECT
    Q_PROPERTY(QString holdShortcutId READ holdShortcutId NOTIFY holdShortcutChanged)
    Q_PROPERTY(QString handsFreeShortcutId READ handsFreeShortcutId NOTIFY handsFreeShortcutChanged)
public:
    explicit OnboardingDialog(OnboardingSetupController *controller,
                              QWidget *parent = nullptr);

    int currentPage() const;
    QString holdShortcutId() const;
    QString handsFreeShortcutId() const;

public slots:
    void showForIncompleteSetup();
    void showForReplay();
    void setInitialHoldShortcut(const QString &shortcutId);
    void setHandsFreeShortcut(const QString &shortcutId);
    Q_INVOKABLE void dismissForLater();
    Q_INVOKABLE void selectShortcut(const QString &shortcutId);
    Q_INVOKABLE void startVoiceTest();
    Q_INVOKABLE void stopVoiceTest();

signals:
    void finishedAndSettingsRequested();
    void modelSelectionChanged(const QString &modelId);
    void shortcutSelectionChanged(const QString &shortcutId);
    void holdShortcutChanged();
    void handsFreeShortcutChanged();
    void voiceTestStartRequested();
    void voiceTestStopRequested();

private:
    void showAtPage(int page);

    OnboardingSetupController *controller_;
    bool initiallyPlaced_ = false;
    QString holdShortcutId_ = QStringLiteral("right_alt");
    QString handsFreeShortcutId_ = QStringLiteral("right_ctrl");
};
