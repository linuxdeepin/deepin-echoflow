// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "SettingsDialog.h"

#include "SettingsViewModel.h"

#include <QCursor>
#include <QDebug>
#include <QGuiApplication>
#include <QScreen>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickItem>
#include <QQuickWindow>
#include <QUrl>
#include <QWidget>

#include <DSettings>

namespace echoflow {

SettingsDialog::SettingsDialog(Dtk::Core::DSettings *settings, const QString &controlPath,
                               QObject *parent)
    : QObject(parent) {
    rowHost_ = new QWidget;
    viewModel_ = new SettingsViewModel(settings, controlPath, rowHost_, this);
    engine_ = new QQmlApplicationEngine(this);
    engine_->setInitialProperties({
        {QStringLiteral("settingsBridge"), QVariant::fromValue(static_cast<QObject *>(viewModel_))}
    });
    engine_->load(QUrl(QStringLiteral("qrc:/qml/Settings.qml")));

    for (QObject *object : engine_->rootObjects()) {
        if (auto *candidate = qobject_cast<QQuickWindow *>(object)) {
            if (candidate->objectName() == QLatin1String("echoFlowSettingsWindow")) {
                window_ = candidate;
                break;
            }
        }
    }
    if (!window_) {
        qCritical() << "Settings QML did not create a top-level QQuickWindow";
        return;
    }

    window_->setTitle(tr("EchoFlow Settings"));
    window_->setMinimumSize(QSize(760, 560));
    window_->resize(800, 600);
    viewModel_->setWindow(window_);
    connect(viewModel_, &SettingsViewModel::usageGuideRequested,
            this, &SettingsDialog::usageGuideRequested);
    connect(window_, &QQuickWindow::visibleChanged, this, [this](bool visible) {
        if (!visible) emit closed();
    });
}

SettingsDialog::~SettingsDialog() {
    delete engine_;
    delete rowHost_;
}


void SettingsDialog::show() {
    if (!window_) return;
    if (!initiallyPlaced_) {
        QScreen *screen = QGuiApplication::screenAt(QCursor::pos());
        if (!screen) screen = QGuiApplication::primaryScreen();
        if (screen) {
            window_->setScreen(screen);
            const QRect area = screen->availableGeometry();
            window_->setPosition(area.x() + (area.width() - window_->width()) / 2,
                                 area.y() + (area.height() - window_->height()) / 2);
        }
        initiallyPlaced_ = true;
    }
    window_->show();
}

void SettingsDialog::setCurrentPage(int page) {
    if (window_) window_->setProperty("currentPage", page);
}

void SettingsDialog::raise() {
    if (window_) window_->raise();
}

void SettingsDialog::activateWindow() {
    if (window_) window_->requestActivate();
}

void SettingsDialog::applyShortcutCapture(const QString &key, const QString &token, const QString &shortcutId) {
    if (viewModel_) viewModel_->applyCapturedShortcut(key, token, shortcutId);
}

} // namespace echoflow
