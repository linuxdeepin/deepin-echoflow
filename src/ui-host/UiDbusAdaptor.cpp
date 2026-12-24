// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "UiDbusAdaptor.h"

#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

UiDbusAdaptor::UiDbusAdaptor(QObject *parent)
    : QDBusAbstractAdaptor(parent)
{
}

void UiDbusAdaptor::EnsureRunning()
{
    // D-Bus activation starts the host before dispatching this method.
}

void UiDbusAdaptor::Activate()
{
    emit activateRequested();
}

void UiDbusAdaptor::ShowGuide()
{
    emit guideRequested();
}

void UiDbusAdaptor::Quit()
{
    emit quitRequested();
}

QString UiDbusAdaptor::DockMenu() const
{
    QJsonArray items;
    for (const auto &item : {qMakePair(QStringLiteral("guide"), QObject::tr("Usage Guide")),
                             qMakePair(QStringLiteral("settings"), QObject::tr("Settings"))}) {
        QJsonObject entry;
        entry.insert(QStringLiteral("itemId"), item.first);
        entry.insert(QStringLiteral("itemText"), item.second);
        entry.insert(QStringLiteral("isActive"), true);
        items.append(entry);
    }
    QJsonObject menu;
    menu.insert(QStringLiteral("items"), items);
    return QString::fromUtf8(QJsonDocument(menu).toJson(QJsonDocument::Compact));
}
