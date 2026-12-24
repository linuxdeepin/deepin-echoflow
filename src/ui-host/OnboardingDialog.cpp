// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "OnboardingDialog.h"

#include "OnboardingSetupController.h"

#include <QCursor>
#include <QGuiApplication>
#include <QQmlContext>
#include <QQuickItem>
#include <QRegion>
#include <QScreen>
#include <QUrl>

OnboardingDialog::OnboardingDialog(OnboardingSetupController *controller,
                                   QWidget *parent)
    : QQuickView(nullptr)
    , controller_(controller)
{
    Q_UNUSED(parent)
    Q_ASSERT(controller_);

    setObjectName(QStringLiteral("onboardingWindow"));
    setResizeMode(QQuickView::SizeRootObjectToView);
    setFlags(Qt::Dialog | Qt::FramelessWindowHint);
    setModality(Qt::NonModal);
    setColor(Qt::transparent);
    setTitle(QString());
    setMinimumSize(QSize(800, 600));
    setMaximumSize(QSize(800, 600));
    resize(800, 600);
    // QQuickView is frameless; set a native rounded region rather than a
    // full-window QML effect, which can prevent rendering on some drivers.
    constexpr int cornerRadius = 8;
    QRegion roundedMask(QRect(cornerRadius, 0, width() - 2 * cornerRadius, height()));
    roundedMask += QRegion(QRect(0, cornerRadius, width(), height() - 2 * cornerRadius));
    roundedMask += QRegion(QRect(0, 0, 2 * cornerRadius, 2 * cornerRadius), QRegion::Ellipse);
    roundedMask += QRegion(QRect(width() - 2 * cornerRadius, 0,
                                 2 * cornerRadius, 2 * cornerRadius), QRegion::Ellipse);
    roundedMask += QRegion(QRect(0, height() - 2 * cornerRadius,
                                 2 * cornerRadius, 2 * cornerRadius), QRegion::Ellipse);
    roundedMask += QRegion(QRect(width() - 2 * cornerRadius,
                                 height() - 2 * cornerRadius,
                                 2 * cornerRadius, 2 * cornerRadius), QRegion::Ellipse);
    setMask(roundedMask);
    rootContext()->setContextProperty(QStringLiteral("setupController"), controller_);
    rootContext()->setContextProperty(QStringLiteral("onboardingView"), this);
    connect(controller_, &OnboardingSetupController::readyToOpenSettings,
            this, &OnboardingDialog::finishedAndSettingsRequested);
    setSource(QUrl(QStringLiteral("qrc:/qml/Onboarding.qml")));
}

int OnboardingDialog::currentPage() const
{
    return rootObject() ? rootObject()->property("page").toInt() : 0;
}

QString OnboardingDialog::holdShortcutId() const
{
    return holdShortcutId_;
}

QString OnboardingDialog::handsFreeShortcutId() const
{
    return handsFreeShortcutId_;
}

void OnboardingDialog::setHandsFreeShortcut(const QString &shortcutId)
{
    handsFreeShortcutId_ = shortcutId;
    emit handsFreeShortcutChanged();
}

void OnboardingDialog::dismissForLater()
{
    hide();
}

void OnboardingDialog::showForIncompleteSetup()
{
    showAtPage(controller_->hasStarted()
                   || controller_->itemState(SetupItem::Model) == SetupItemState::Running
                   || controller_->hasFailure() ? 3 : 0);
}

void OnboardingDialog::showForReplay()
{
    showAtPage(0);
}

void OnboardingDialog::setInitialHoldShortcut(const QString &shortcutId)
{
    const QString normalized = shortcutId == QStringLiteral("right_alt")
        || shortcutId == QStringLiteral("right_ctrl")
        || shortcutId == QStringLiteral("right_ctrl_alt")
        ? shortcutId : QStringLiteral("right_alt");
    if (holdShortcutId_ == normalized) return;
    if (normalized == handsFreeShortcutId_) return;
    holdShortcutId_ = normalized;
    emit holdShortcutChanged();
}

void OnboardingDialog::selectShortcut(const QString &shortcutId)
{
    if (currentPage() >= 3 || controller_->hasStarted()) return;
    const QString normalized = shortcutId == QStringLiteral("right_alt")
        || shortcutId == QStringLiteral("right_ctrl")
        || shortcutId == QStringLiteral("right_ctrl_alt")
        ? shortcutId : QStringLiteral("right_alt");
    if (holdShortcutId_ == normalized) return;
    if (normalized == handsFreeShortcutId_) return;
    holdShortcutId_ = normalized;
    emit holdShortcutChanged();
    emit shortcutSelectionChanged(holdShortcutId_);
}

void OnboardingDialog::startVoiceTest()
{
    emit voiceTestStartRequested();
}

void OnboardingDialog::stopVoiceTest()
{
    emit voiceTestStopRequested();
}

void OnboardingDialog::showAtPage(int page)
{
    if (rootObject()) {
        rootObject()->setProperty("page", qBound(0, page, 3));
    }
    if (!initiallyPlaced_) {
        QScreen *targetScreen = QGuiApplication::screenAt(QCursor::pos());
        if (!targetScreen) targetScreen = QGuiApplication::primaryScreen();
        if (targetScreen) {
            setScreen(targetScreen);
            const QRect area = targetScreen->availableGeometry();
            setPosition(area.x() + (area.width() - width()) / 2,
                        area.y() + (area.height() - height()) / 2);
        }
        initiallyPlaced_ = true;
    }
    show();
    raise();
    requestActivate();
}
