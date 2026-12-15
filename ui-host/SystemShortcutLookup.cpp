// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "SystemShortcutLookup.h"

#include <QDBusArgument>
#include <QDBusConnection>
#include <QDBusError>
#include <QDBusMessage>
#include <QDBusPendingCallWatcher>
#include <QDBusPendingReply>
#include <QHash>
#include <QStringList>
#include <utility>

namespace echoflow {

static QString systemKeyAccelerator(VoiceShortcut shortcut) {
    struct Modifier { VoiceShortcut left; VoiceShortcut right; const char *tag; };
    static constexpr Modifier groups[] = {
        {VoiceShortcut::LeftCtrl, VoiceShortcut::RightCtrl, "Control"},
        {VoiceShortcut::LeftAlt, VoiceShortcut::RightAlt, "Alt"},
        {VoiceShortcut::LeftShift, VoiceShortcut::RightShift, "Shift"},
        {VoiceShortcut::LeftSuper, VoiceShortcut::RightSuper, "Super"},
    };
    const unsigned modifiers = shortcutModifiers(shortcut);
    const unsigned key = shortcutKey(shortcut);
    if (!key) return {};
    QString keyName;
    if (key) {
        if (isFunctionShortcutKey(key)) keyName = QStringLiteral("F%1").arg(key - kFirstFunctionKey + 1);
        else if (key >= 'a' && key <= 'z') keyName = QString(QChar(static_cast<char>(key))).toUpper();
        else if (key >= '0' && key <= '9') keyName = QChar(static_cast<char>(key));
        else if (key == ' ') keyName = QStringLiteral("space");
        else {
            static const QHash<char, QString> names{
                {'!', QStringLiteral("exclam")}, {'@', QStringLiteral("at")}, {'#', QStringLiteral("numbersign")},
                {'$', QStringLiteral("dollar")}, {'%', QStringLiteral("percent")}, {'^', QStringLiteral("asciicircum")},
                {'&', QStringLiteral("ampersand")}, {'*', QStringLiteral("asterisk")}, {'(', QStringLiteral("parenleft")},
                {')', QStringLiteral("parenright")}, {'_', QStringLiteral("underscore")}, {'+', QStringLiteral("plus")},
                {'{', QStringLiteral("braceleft")}, {'}', QStringLiteral("braceright")}, {'|', QStringLiteral("bar")},
                {':', QStringLiteral("colon")}, {'"', QStringLiteral("quotedbl")}, {'<', QStringLiteral("less")},
                {'>', QStringLiteral("greater")}, {'?', QStringLiteral("question")}, {'-', QStringLiteral("minus")},
                {'=', QStringLiteral("equal")}, {'[', QStringLiteral("bracketleft")}, {']', QStringLiteral("bracketright")},
                {'\\', QStringLiteral("backslash")}, {';', QStringLiteral("semicolon")}, {'\'', QStringLiteral("apostrophe")},
                {',', QStringLiteral("comma")}, {'.', QStringLiteral("period")}, {'/', QStringLiteral("slash")},
                {'~', QStringLiteral("asciitilde")}, {'`', QStringLiteral("grave")}
            };
            keyName = names.value(static_cast<char>(key));
        }
    }
    if (keyName.isEmpty()) return {};
    QString result;
    for (const auto &group : groups) {
        if (modifiers & (static_cast<unsigned>(group.left) | static_cast<unsigned>(group.right)))
            result += QLatin1Char('<') + QString::fromLatin1(group.tag) + QLatin1Char('>');
    }
    return result + keyName;
}

QStringList systemShortcutAccelerators(VoiceShortcut shortcut) {
    if (shortcutKey(shortcut)) {
        const QString accelerator = systemKeyAccelerator(shortcut);
        if (accelerator.isEmpty()) return {};
        QStringList result{accelerator};
        const unsigned key = shortcutKey(shortcut);
        if (key > ' ' && key <= '~' && !((key >= 'a' && key <= 'z') || (key >= '0' && key <= '9'))) {
            const qsizetype end = accelerator.lastIndexOf(QLatin1Char('>'));
            result << accelerator.left(end + 1) + QChar(static_cast<char>(key));
        }
        result.removeDuplicates();
        return result;
    }
    struct Modifier { VoiceShortcut left; VoiceShortcut right; const char *name; };
    static constexpr Modifier groups[] = {
        {VoiceShortcut::LeftCtrl, VoiceShortcut::RightCtrl, "Control"},
        {VoiceShortcut::LeftAlt, VoiceShortcut::RightAlt, "Alt"},
        {VoiceShortcut::LeftShift, VoiceShortcut::RightShift, "Shift"},
        {VoiceShortcut::LeftSuper, VoiceShortcut::RightSuper, "Super"},
    };
    const unsigned modifiers = shortcutModifiers(shortcut);
    QStringList result;
    // The system may name any modifier as the final key and preserve its side.
    for (auto primary = std::rbegin(groups); primary != std::rend(groups); ++primary) {
        const unsigned left = static_cast<unsigned>(primary->left);
        const unsigned right = static_cast<unsigned>(primary->right);
        if (!(modifiers & (left | right))) continue;
        QString prefix;
        for (const auto &group : groups) {
            if (&group != &*primary && (modifiers & (static_cast<unsigned>(group.left)
                                                     | static_cast<unsigned>(group.right))))
                prefix += QLatin1Char('<') + QString::fromLatin1(group.name) + QLatin1Char('>');
        }
        const QString name = QString::fromLatin1(primary->name);
        const bool leftFirst = (modifiers & left) != 0;
        result << prefix + name + (leftFirst ? QStringLiteral("_L") : QStringLiteral("_R"));
        result << prefix + name + (leftFirst ? QStringLiteral("_R") : QStringLiteral("_L"));
    }
    result.removeDuplicates();
    return result;
}

void querySystemShortcut(const QString &accelerator, QObject *context, SystemShortcutCallback callback) {
    queryShortcutOnService(QStringLiteral("org.deepin.dde.Keybinding1"), accelerator, context, std::move(callback));
}

void queryShortcutOnService(const QString &service, const QString &accelerator,
                            QObject *context, SystemShortcutCallback callback) {
    if (!QDBusConnection::sessionBus().isConnected()) {
        callback({false, {}, true});
        return;
    }
    auto request = QDBusMessage::createMethodCall(service,
        QStringLiteral("/org/deepin/dde/Keybinding1"), QStringLiteral("org.deepin.dde.Keybinding1"),
        QStringLiteral("LookupConflictShortcut"));
    request << accelerator;
    auto *watcher = new QDBusPendingCallWatcher(QDBusConnection::sessionBus().asyncCall(request, 2000), context);
    QObject::connect(watcher, &QDBusPendingCallWatcher::finished, context,
        [watcher, callback = std::move(callback)]() mutable {
            const QDBusMessage reply = watcher->reply();
            watcher->deleteLater();
            if (reply.type() == QDBusMessage::ErrorMessage) {
                const QDBusError error(reply);
                const bool unavailable = error.type() == QDBusError::ServiceUnknown
                    || error.type() == QDBusError::UnknownMethod
                    || error.type() == QDBusError::UnknownObject
                    || error.type() == QDBusError::UnknownInterface
                    || error.name() == QLatin1String("org.freedesktop.DBus.Error.NameHasNoOwner");
                callback({false, {}, unavailable});
                return;
            }
            if (reply.arguments().size() != 1 || !reply.arguments().first().canConvert<QDBusArgument>()) {
                callback({});
                return;
            }
            const auto argument = qvariant_cast<QDBusArgument>(reply.arguments().first());
            QString id, name, category, localized, localizedCategory;
            QStringList hotkeys;
            bool custom = false, modifiable = false;
            if (argument.currentSignature() != QLatin1String("(sssasssbb)")) {
                callback({});
                return;
            }
            argument.beginStructure();
            argument >> id >> name >> category >> hotkeys >> localized >> localizedCategory >> custom >> modifiable;
            argument.endStructure();
            const QString label = !localized.isEmpty() ? localized : (!name.isEmpty() ? name : id);
            callback({true, id.isEmpty() ? QString() : label});
        });
}

} // namespace echoflow
