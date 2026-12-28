// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include "EchoFlowSettings.h"

#include "ModelCatalog.h"

#include <QDir>
#include <QDBusConnection>
#include <algorithm>
#include <QDBusArgument>
#include <QDBusMessage>
#include <QElapsedTimer>
#include <QDBusObjectPath>
#include <QDBusServiceWatcher>
#include <QTimer>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QList>
#include <QMap>
#include <QSettings>
#include <QStandardPaths>
#include <QStringList>
#include <QVariant>

#include <DSettings>
#include <DSettingsOption>
#include <qsettingbackend.h>

namespace echoflow {

namespace {

const QString kRecognitionModel = QStringLiteral("basic.model.model_name");
const QString kPolishModel = QStringLiteral("basic.polish.model_name");
const QString kPolishEnabled = QStringLiteral("basic.polish.enabled");

struct AudioSourceItem {
    QString name;
    QString description;
};

QString ddeAudioServiceName() {
#ifdef ECHOFLOW_TESTING
    const QString testService = qEnvironmentVariable("ECHOFLOW_DDE_AUDIO_SERVICE");
    if (!testService.isEmpty()) return testService;
#endif
    return QStringLiteral("org.deepin.dde.Audio1");
}

QString sourceDisplayName(const AudioSourceItem &source, const QMap<QString, int> &descriptionCounts) {
    QString description = source.description;
    const QString controllerPrefix =
        QStringLiteral("Family 17h/19h HD Audio Controller ");
    if (description.startsWith(controllerPrefix)) {
        description = description.mid(controllerPrefix.size());
    }

    if (descriptionCounts.value(source.description) <= 1) {
        return description;
    }
    return description + QStringLiteral(" (") + source.name + QStringLiteral(")");
}

bool ddeAudioServiceRegistered(const QDBusConnection &bus, int timeoutMs) {
    if (timeoutMs <= 0) return false;
    auto message = QDBusMessage::createMethodCall(
        QStringLiteral("org.freedesktop.DBus"), QStringLiteral("/org/freedesktop/DBus"),
        QStringLiteral("org.freedesktop.DBus"), QStringLiteral("NameHasOwner"));
    message << ddeAudioServiceName();
    const auto reply = bus.call(message, QDBus::Block, timeoutMs);
    return reply.type() == QDBusMessage::ReplyMessage
        && !reply.arguments().isEmpty() && reply.arguments().front().toBool();
}

QVariantMap ddeProperties(const QDBusConnection &bus, const QString &path,
                          const QString &interfaceName, int timeoutMs, bool *ok) {
    *ok = false;
    if (timeoutMs <= 0) return {};
    auto message = QDBusMessage::createMethodCall(
        ddeAudioServiceName(), path,
        QStringLiteral("org.freedesktop.DBus.Properties"), QStringLiteral("GetAll"));
    message << interfaceName;
    const auto reply = bus.call(message, QDBus::Block, timeoutMs);
    *ok = reply.type() == QDBusMessage::ReplyMessage && !reply.arguments().isEmpty();
    if (!*ok) return {};
    QVariantMap properties;
    const auto argument = reply.arguments().front().value<QDBusArgument>();
    argument >> properties;
    return properties;
}

QString activePortDescription(const QVariant &value) {
    if (value.canConvert<QDBusArgument>()) {
        const auto argument = value.value<QDBusArgument>();
        if (argument.currentType() == QDBusArgument::StructureType) {
            QString portName;
            QString description;
            uchar availability = 0;
            argument.beginStructure();
            argument >> portName >> description >> availability;
            argument.endStructure();
            if (!description.isEmpty()) return description;
        }
    }
    const auto tuple = value.toList();
    return tuple.size() > 1 ? tuple.at(1).toString() : QString();
}

QList<AudioSourceItem> queryAudioSources(bool *ok) {
    *ok = false;
    constexpr int kDbusTimeoutMs = 1800;
    QElapsedTimer deadline;
    deadline.start();
    const auto remainingMs = [&deadline] {
        return std::max(0, kDbusTimeoutMs - static_cast<int>(deadline.elapsed()));
    };
    const auto bus = QDBusConnection::sessionBus();
    if (!bus.isConnected() || remainingMs() == 0
        || !ddeAudioServiceRegistered(bus, remainingMs())) return {};

    bool rootPropertiesOk = false;
    const auto root = ddeProperties(bus, QStringLiteral("/org/deepin/dde/Audio1"),
        QStringLiteral("org.deepin.dde.Audio1"), remainingMs(), &rootPropertiesOk);
    const QString cardsJson = root.value(QStringLiteral("CardsWithoutUnavailable")).toString();
    const QVariant sourcesValue = root.value(QStringLiteral("Sources"));
    if (!rootPropertiesOk || remainingMs() == 0 || cardsJson.isEmpty() || !sourcesValue.isValid()) return {};

    const auto document = QJsonDocument::fromJson(cardsJson.toUtf8());
    if (!document.isArray()) return {};

    struct InputCard {
        QString name;
        QString fallbackPortDescription;
    };
    QMap<uint, InputCard> inputCards;
    for (const auto &cardValue : document.array()) {
        const auto card = cardValue.toObject();
        const uint cardId = card.value(QStringLiteral("Id")).toVariant().toUInt();
        const QString cardName = card.value(QStringLiteral("Name")).toString();
        QString fallbackPortDescription;
        for (const auto &portValue : card.value(QStringLiteral("Ports")).toArray()) {
            const auto port = portValue.toObject();
            // DDE Audio1 uses Direction=2 for capture/input ports.
            if (port.value(QStringLiteral("Direction")).toInt() == 2
                && port.value(QStringLiteral("Enabled")).toBool()) {
                fallbackPortDescription = port.value(QStringLiteral("Description")).toString();
                break;
            }
        }
        if (!cardName.isEmpty() && !fallbackPortDescription.isEmpty()) {
            inputCards.insert(cardId, {cardName, fallbackPortDescription});
        }
    }

    QList<QDBusObjectPath> sourcePaths;
    if (sourcesValue.canConvert<QList<QDBusObjectPath>>()) {
        sourcePaths = sourcesValue.value<QList<QDBusObjectPath>>();
    } else if (sourcesValue.canConvert<QDBusArgument>()) {
        const auto argument = sourcesValue.value<QDBusArgument>();
        argument >> sourcePaths;
    } else {
        for (const auto &value : sourcesValue.toList()) {
            if (value.canConvert<QDBusObjectPath>()) {
                sourcePaths.push_back(value.value<QDBusObjectPath>());
            }
        }
    }

    QList<AudioSourceItem> result;
    for (const auto &sourcePath : sourcePaths) {
        if (remainingMs() == 0) return {};
        bool sourcePropertiesOk = false;
        const auto source = ddeProperties(bus, sourcePath.path(),
            QStringLiteral("org.deepin.dde.Audio1.Source"), remainingMs(), &sourcePropertiesOk);
        if (!sourcePropertiesOk) return {}; // keep the last known list on an incomplete snapshot
        const uint cardId = source.value(QStringLiteral("Card")).toUInt();
        const auto card = inputCards.constFind(cardId);
        const QString sourceName = source.value(QStringLiteral("Name")).toString();
        if (card == inputCards.cend() || sourceName.isEmpty()) continue;

        // Prefer the currently active input port, matching Control Center.
        // Fall back to an enabled input port if DDE does not expose ActivePort.
        QString portDescription = activePortDescription(source.value(QStringLiteral("ActivePort")));
        if (portDescription.isEmpty()) portDescription = card->fallbackPortDescription;
        const QString label = portDescription + QStringLiteral(" (") + card->name + QStringLiteral(")");
        result.push_back({sourceName, label});
    }
    *ok = true;
    return result;
}

} // namespace

EchoFlowSettings *EchoFlowSettings::instance() {
    static EchoFlowSettings instance;
    return &instance;
}

EchoFlowSettings::EchoFlowSettings(QObject *parent) : QObject(parent) {}

EchoFlowSettings::~EchoFlowSettings() = default;

bool EchoFlowSettings::init(const QString &configPath) {
    QFile schemaFile(QStringLiteral(":/settings/settings-schema.json"));
    if (!schemaFile.open(QIODevice::ReadOnly)) {
        return false;
    }

    dsettings_ = Dtk::Core::DSettings::fromJson(schemaFile.readAll());
    if (!dsettings_) {
        return false;
    }

    populateComboBoxes();

    configPath_ = configPath;
    QDir().mkpath(QFileInfo(configPath_).path());

    if (!QFile::exists(configPath_)) {
        const QStringList paths = {
            QStringLiteral("basic.model.model_name"),
            QStringLiteral("basic.recognition.language"),
            QStringLiteral("other.output.punctuation_mode"),
            QStringLiteral("other.output.english_number_spacing"),
            QStringLiteral("basic.recognition.stream_transcription"),
            QStringLiteral("basic.recognition.noise_suppression"),
            QStringLiteral("basic.recognition.stream_step_ms"),
            kPolishEnabled,
            QStringLiteral("basic.polish.model_name"),
            QStringLiteral("basic.recording.min_record_seconds"),
            QStringLiteral("basic.recording.rate"),
            QStringLiteral("basic.recording.channels"),
            QStringLiteral("basic.recording.format"),
            QStringLiteral("basic.recording.source"),
            QStringLiteral("basic.interaction.focus_hint"),
            QStringLiteral("basic.interaction.global_wakeup"),
            QStringLiteral("basic.interaction.keyboard_hold"),
            QStringLiteral("basic.interaction.keyboard_hands_free"),
            QStringLiteral("basic.model.mirror"),
            QStringLiteral("advanced.runtime.asr_timeout_seconds"),
            QStringLiteral("advanced.storage.recordings_dir"),
            QStringLiteral("advanced.storage.save_live_debug_audio"),
        };
        QSettings defaultSettings(configPath_, QSettings::IniFormat);
        for (const QString &path : paths) {
            Dtk::Core::DSettingsOption *option = dsettings_->option(path);
            if (option) {
                defaultSettings.setValue(path + QStringLiteral("/value"), option->defaultValue());
            }
        }
        defaultSettings.sync();
    }

    // Migrate the retired boolean into the new punctuation enum once. This
    // keeps the settings UI and the service in sync for existing installations.
    QSettings existingSettings(configPath_, QSettings::IniFormat);
    const QString punctuationValue = QStringLiteral(
        "other.output.punctuation_mode/value");
    const QString legacyPunctuationValue = QStringLiteral(
        "basic.recognition.strip_trailing_punctuation/value");
    if (!existingSettings.contains(punctuationValue)
        && existingSettings.contains(legacyPunctuationValue)) {
        const bool stripLegacy = existingSettings.value(legacyPunctuationValue).toBool();
        existingSettings.setValue(punctuationValue,
            stripLegacy ? QStringLiteral("no_trailing_period") : QStringLiteral("keep"));
        existingSettings.remove(legacyPunctuationValue);
        existingSettings.sync();
    }

    // Ensure keyboard shortcut keys exist; fill defaults for missing entries
    // without overwriting user-saved values (e.g. after upgrade from an
    // older version that did not persist these keys).
    const QString keyboardHoldValue = QStringLiteral("basic.interaction.keyboard_hold/value");
    const QString keyboardHandsFreeValue = QStringLiteral("basic.interaction.keyboard_hands_free/value");
    bool keyboardSettingsChanged = false;
    if (!existingSettings.contains(keyboardHoldValue)) {
        Dtk::Core::DSettingsOption *opt = dsettings_->option(QStringLiteral("basic.interaction.keyboard_hold"));
        if (opt) { existingSettings.setValue(keyboardHoldValue, opt->defaultValue()); keyboardSettingsChanged = true; }
    }
    if (!existingSettings.contains(keyboardHandsFreeValue)) {
        Dtk::Core::DSettingsOption *opt = dsettings_->option(QStringLiteral("basic.interaction.keyboard_hands_free"));
        if (opt) { existingSettings.setValue(keyboardHandsFreeValue, opt->defaultValue()); keyboardSettingsChanged = true; }
    }
    if (keyboardSettingsChanged) existingSettings.sync();

    backend_ = new Dtk::Core::QSettingBackend(configPath_);
    dsettings_->setBackend(backend_);
    refreshModelNameItems();
    refreshKeyboardShortcutItems();
    const auto updateShortcuts = [this](const QString &key, const QVariant &) {
        if (key == QLatin1String(kKeyboardHoldKey) || key == QLatin1String(kKeyboardHandsFreeKey)) {
            refreshKeyboardShortcutItems();
            sync();
        } else if (key == QLatin1String(kGlobalWakeupKey)) {
            // The Fcitx addon reads this setting directly from the active config
            // on each shortcut press, so persist immediately without a daemon reload.
            sync();
        }
    };
    connect(dsettings_, &Dtk::Core::DSettings::valueChanged, this, updateShortcuts);
    connect(dsettings_, &Dtk::Core::DSettings::valueChanged, this, [this](const QString &key) {
        if (key == QLatin1String("basic.recording.source")) updateAudioSourceChoices();
    });
    audioRefreshTimer_ = new QTimer(this);
    audioRefreshTimer_->setSingleShot(true);
    audioRefreshTimer_->setInterval(250);
    connect(audioRefreshTimer_, &QTimer::timeout, this, &EchoFlowSettings::refreshAudioSources);
    auto bus = QDBusConnection::sessionBus();
    bus.connect(QStringLiteral("org.deepin.dde.Audio1"), QStringLiteral("/org/deepin/dde/Audio1"),
                QStringLiteral("org.freedesktop.DBus.Properties"), QStringLiteral("PropertiesChanged"),
                this, SLOT(audioPropertiesChanged(QString,QVariantMap,QStringList)));
    auto *watcher = new QDBusServiceWatcher(QStringLiteral("org.deepin.dde.Audio1"), bus,
                                            QDBusServiceWatcher::WatchForRegistration, this);
    connect(watcher, &QDBusServiceWatcher::serviceRegistered, this, [this] { audioRefreshTimer_->start(); });
    updateAudioSourceChoices();
    refreshAudioSources();

    return true;
}

QString EchoFlowSettings::configPath() const {
    return configPath_;
}

Dtk::Core::DSettings *EchoFlowSettings::dsettings() const {
    return dsettings_;
}

void EchoFlowSettings::sync() {
    if (dsettings_) {
        dsettings_->sync();
    }
}

QString voiceShortcutLabel(VoiceShortcut shortcut) {
    switch (shortcut) {
    case VoiceShortcut::RightCtrl: return QObject::tr("Right Ctrl");
    case VoiceShortcut::RightAlt: return QObject::tr("Right Alt");
    case VoiceShortcut::Both: return QObject::tr("Right Alt + Right Ctrl");
    case VoiceShortcut::LeftCtrl: return QObject::tr("Left Ctrl");
    case VoiceShortcut::LeftAlt: return QObject::tr("Left Alt");
    case VoiceShortcut::LeftShift: return QObject::tr("Left Shift");
    case VoiceShortcut::RightShift: return QObject::tr("Right Shift");
    case VoiceShortcut::LeftSuper: return QObject::tr("Left Super");
    case VoiceShortcut::RightSuper: return QObject::tr("Right Super");
    case VoiceShortcut::None: return QObject::tr("None");
    }
    QStringList parts;
    const unsigned modifiers = shortcutModifiers(shortcut);
    if (modifiers & static_cast<unsigned>(VoiceShortcut::LeftCtrl)) parts << QObject::tr("Left Ctrl");
    if (modifiers & static_cast<unsigned>(VoiceShortcut::RightCtrl)) parts << QObject::tr("Right Ctrl");
    if (modifiers & static_cast<unsigned>(VoiceShortcut::LeftAlt)) parts << QObject::tr("Left Alt");
    if (modifiers & static_cast<unsigned>(VoiceShortcut::RightAlt)) parts << QObject::tr("Right Alt");
    if (modifiers & static_cast<unsigned>(VoiceShortcut::LeftShift)) parts << QObject::tr("Left Shift");
    if (modifiers & static_cast<unsigned>(VoiceShortcut::RightShift)) parts << QObject::tr("Right Shift");
    if (modifiers & static_cast<unsigned>(VoiceShortcut::LeftSuper)) parts << QObject::tr("Left Super");
    if (modifiers & static_cast<unsigned>(VoiceShortcut::RightSuper)) parts << QObject::tr("Right Super");
    const unsigned key = shortcutKey(shortcut);
    if (isFunctionShortcutKey(key)) parts << QStringLiteral("F%1").arg(key - kFirstFunctionKey + 1);
    else if (key == ' ') parts << QObject::tr("Space");
    else if (key) parts << QString(QChar(static_cast<char>(key))).toUpper();
    return parts.join(QStringLiteral(" + "));
}

VoiceShortcuts EchoFlowSettings::keyboardShortcuts() const {
    const auto hold = dsettings_->value(QLatin1String(kKeyboardHoldKey)).toString();
    const auto handsFree = dsettings_->value(QLatin1String(kKeyboardHandsFreeKey)).toString();
    VoiceShortcuts result;
    result.hold = voiceShortcutFromId(hold.toStdString(), result.hold);
    result.handsFree = voiceShortcutFromId(handsFree.toStdString(), result.handsFree);
    result.globalWakeup = dsettings_->value(QLatin1String(kGlobalWakeupKey)).toBool();
    if (result.hold == result.handsFree) result.handsFree = VoiceShortcut::None;
    return result;
}

void EchoFlowSettings::refreshKeyboardShortcutItems() {
    const auto shortcuts = keyboardShortcuts();
    const auto refresh = [this](const char *key, VoiceShortcut current, VoiceShortcut other) {
        const auto name = QString::fromLatin1(key);
        const auto id = QString::fromStdString(voiceShortcutId(current));
        auto option = dsettings_->option(name);
        if (option->value().toString() != id) option->setValue(id);
        QStringList keys;
        QStringList names;
        for (const auto &choice : kVoiceShortcutChoices) {
            if (choice.shortcut != VoiceShortcut::None && choice.shortcut == other) continue;
            keys << QString::fromLatin1(choice.id);
            names << voiceShortcutLabel(choice.shortcut);
        }
        if (!keys.contains(id)) { keys << id; names << voiceShortcutLabel(current); }
        setComboBoxItems(dsettings_, name, keys, names);
    };
    refresh(kKeyboardHoldKey, shortcuts.hold, shortcuts.handsFree);
    refresh(kKeyboardHandsFreeKey, shortcuts.handsFree, shortcuts.hold);
}

void EchoFlowSettings::populateComboBoxes() {
    // model_name items are populated dynamically by refreshModelNameItems()
    // (only downloaded models, plus the current recognition selection).
    setComboBoxItems(dsettings_, QStringLiteral("basic.model.mirror"),
                     QStringList{QStringLiteral("hf-mirror"),
                                 QStringLiteral("official")});
    setComboBoxItems(dsettings_, QStringLiteral("basic.recognition.language"),
                     QStringList{QString(), QStringLiteral("Chinese"),
                                  QStringLiteral("English"), QStringLiteral("Spanish"),
                                  QStringLiteral("Portuguese"), QStringLiteral("French"),
                                  QStringLiteral("Italian")},
                     QStringList{QStringLiteral("Follow system language"), QStringLiteral("Chinese"),
                                  QStringLiteral("English"), QStringLiteral("Spanish"),
                                  QStringLiteral("Portuguese"), QStringLiteral("French"),
                                  QStringLiteral("Italian")});
    setComboBoxItems(dsettings_, QStringLiteral("other.output.punctuation_mode"),
                     QStringList{QStringLiteral("keep"), QStringLiteral("replace_with_space"),
                                  QStringLiteral("no_trailing_period")},
                     QStringList{tr("Keep all punctuation"), tr("Replace punctuation with spaces"),
                                  tr("No sentence-final period")});
    setComboBoxItems(dsettings_, QStringLiteral("other.output.english_number_spacing"),
                     QStringList{QStringLiteral("none"), QStringLiteral("with_spaces")},
                     QStringList{tr("No spaces"), tr("Add spaces around English and numbers")});
    setComboBoxItems(dsettings_, QStringLiteral("basic.recording.rate"),
                     QStringList{QStringLiteral("8000"), QStringLiteral("16000"),
                                  QStringLiteral("22050"), QStringLiteral("44100"),
                                  QStringLiteral("48000")});
    setComboBoxItems(dsettings_, QStringLiteral("basic.recording.channels"),
                     QStringList{QStringLiteral("1"), QStringLiteral("2")});
    setComboBoxItems(dsettings_, QStringLiteral("basic.recording.format"),
                     QStringList{QStringLiteral("s16"), QStringLiteral("s32"),
                                  QStringLiteral("f32"), QStringLiteral("u8")});

    setComboBoxItems(dsettings_, QStringLiteral("basic.recording.source"),
                     QStringList{QString()}, QStringList{QStringLiteral("System microphone")});
}

Dtk::Core::DSettingsOption *EchoFlowSettings::modelSelection(const ModelEntry &entry) const {
    return dsettings_ ? dsettings_->option(findPolishModel(entry.id) ? kPolishModel
                                                                  : kRecognitionModel)
                      : nullptr;
}

std::filesystem::path EchoFlowSettings::modelDirectory(const ModelEntry &entry) const {
    return std::filesystem::path(QFileInfo(configPath_).absolutePath().toStdString()) / entry.id;
}

void EchoFlowSettings::refreshModelNameItems() {
    if (!dsettings_) {
        return;
    }
    const auto refresh = [this](const QString &key, const std::vector<ModelEntry> &catalog) {
        auto option = dsettings_->option(key);
        if (!option) {
            return;
        }
        const QString current = option->value().toString();
        const bool isPolish = key == kPolishModel;
        QStringList keys;
        QStringList names;
        for (const ModelEntry &entry : catalog) {
            const QString id = QString::fromStdString(entry.id);
            if ((!isPolish && id == current) || isModelPresent(modelDirectory(entry), entry)) {
                keys << id;
                names << (isPolish ? QString::fromStdString(entry.displayName) : id);
            }
        }
        if (isPolish) {
            if (!keys.contains(current)) {
                option->setValue(keys.value(0, QStringLiteral("")));
            }
            if (keys.isEmpty()) {
                if (auto enabled = dsettings_->option(kPolishEnabled)) {
                    enabled->setValue(false);
                }
            }
        } else if (!current.isEmpty() && !keys.contains(current)) {
            keys.prepend(current);
            names.prepend(current);
        }
        setComboBoxItems(dsettings_, key, keys, names);
    };
    refresh(kRecognitionModel, modelCatalog());
    refresh(kPolishModel, polishModelCatalog());
}

void EchoFlowSettings::audioPropertiesChanged(const QString &interface, const QVariantMap &changed,
                                              const QStringList &invalidated) {
    const auto cards = QStringLiteral("CardsWithoutUnavailable");
    const auto sources = QStringLiteral("Sources");
    if (interface == QLatin1String("org.deepin.dde.Audio1")
        && (changed.contains(cards) || invalidated.contains(cards)
            || changed.contains(sources) || invalidated.contains(sources))) {
        audioRefreshTimer_->start();
    }
}

void EchoFlowSettings::refreshAudioSources() {
    if (audioRefreshRunning_) {
        audioRefreshAgain_ = true;
        return;
    }
    audioRefreshRunning_ = true;

    bool success = false;
    const auto sources = queryAudioSources(&success);
    if (success && !audioRefreshAgain_) {
        QMap<QString, int> counts;
        for (const auto &source : sources) ++counts[source.description];
        audioSources_.clear();
        for (const auto &source : sources) {
            audioSources_.insert(source.name, sourceDisplayName(source, counts));
        }
        auto option = dsettings_->option(QStringLiteral("basic.recording.source"));
        if (option && !option->value().toString().isEmpty()
            && !audioSources_.contains(option->value().toString())) {
            option->setValue(QString());
            sync();
            emit microphoneFallbackToSystem();
        }
        updateAudioSourceChoices();
    }

    audioRefreshRunning_ = false;
    if (audioRefreshAgain_) {
        audioRefreshAgain_ = false;
        audioRefreshTimer_->start();
    }
}

void EchoFlowSettings::updateAudioSourceChoices() {
    if (!dsettings_) return;
    auto option = dsettings_->option(QStringLiteral("basic.recording.source"));
    if (!option) return;
    QStringList keys{QString()};
    QStringList values{QStringLiteral("System microphone")};
    for (auto it = audioSources_.cbegin(); it != audioSources_.cend(); ++it) {
        keys << it.key();
        values << it.value();
    }
    setComboBoxItems(dsettings_, QStringLiteral("basic.recording.source"), keys, values);
}

void EchoFlowSettings::setComboBoxItems(Dtk::Core::DSettings *settings,
                                        const QString &path,
                                        const QStringList &items) {
    setComboBoxItems(settings, path, items, items);
}

void EchoFlowSettings::setComboBoxItems(Dtk::Core::DSettings *settings,
                                        const QString &path,
                                        const QStringList &keys,
                                        const QStringList &values) {
    if (!settings) {
        return;
    }
    Dtk::Core::DSettingsOption *option = settings->option(path);
    if (!option) {
        return;
    }
    option->setData(QStringLiteral("items"),
                    QMap<QString, QVariant>{{QStringLiteral("keys"), keys},
                                            {QStringLiteral("values"), values}});
}

} // namespace echoflow
