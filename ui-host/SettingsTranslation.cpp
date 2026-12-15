// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

#include <QObject>
#include <QString>

namespace echoflow {

// DSettings renders schema names and combobox values through QObject::tr
// (empty translate context), but lupdate cannot extract strings from JSON.
// This shim lists every user-visible string from settings-schema.json plus
// the combobox values set programmatically in EchoFlowSettings so they land
// in the .ts files under the QObject context. Keep it in sync with the
// schema; it has no runtime effect.
void generateSettingsTranslate() {
    auto use = [](const QString&) {};
    use(QObject::tr("Getting Started"));
    use(QObject::tr("Usage Guide"));
    use(QObject::tr("Voice Input"));
    use(QObject::tr("Smart Polish"));
    use(QObject::tr("Voice and Input"));
    use(QObject::tr("Add Models"));
    use(QObject::tr("Input Methods"));
    use(QObject::tr("Voice Status"));
    use(QObject::tr("Hold-to-talk mode"));
    use(QObject::tr("Hands-free mode"));
    use(QObject::tr("Hold left mouse button"));
    use(QObject::tr("Hold to talk, release to finish"));
    use(QObject::tr("Press once to start speaking, then press any key to finish"));
    use(QObject::tr("Hold the left mouse button to talk, release to finish"));
    use(QObject::tr("Show voice hint on text input focus"));
    use(QObject::tr("About %1, recommended"));
    use(QObject::tr("About %1, better quality"));
    use(QObject::tr("Search"));
    use(QObject::tr("Global wake-up"));
    use(QObject::tr("Enable the global shortcut to start voice input from any input method"));
    use(QObject::tr("Advanced Settings"));
    use(QObject::tr("Basic Settings"));
    use(QObject::tr("Recognition Model"));
    use(QObject::tr("Model"));
    use(QObject::tr("Download Mirror"));
    use(QObject::tr("Recognition Options"));
    use(QObject::tr("Recognition Language"));
    use(QObject::tr("Other Settings"));
    use(QObject::tr("Text Formatting"));
    use(QObject::tr("Punctuation Display"));
    use(QObject::tr("English and Number Spacing"));
    use(QObject::tr("No spaces"));
    use(QObject::tr("Add spaces around English and numbers"));
    use(QObject::tr("Keep all punctuation"));
    use(QObject::tr("Replace punctuation with spaces"));
    use(QObject::tr("No sentence-final period"));
    use(QObject::tr("Enable streaming transcription"));
    use(QObject::tr("Reduce microphone noise"));
    use(QObject::tr("Transcription update interval (ms)"));
    use(QObject::tr("Polish Model"));
    use(QObject::tr("Add Polish Model"));
    use(QObject::tr("Download a polish model before enabling smart polish."));
    use(QObject::tr("Smart Text Organization"));
    use(QObject::tr("After voice input, remove fillers such as “ah” and “um”."));
    use(QObject::tr("Download a polish model to enable polishing."));
    use(QObject::tr("Refine recognition results with a local language model "
                    "before committing (removes filler words and "
                    "self-corrections, adds punctuation)"));
    use(QObject::tr("Recording"));
    use(QObject::tr("Microphone"));
    use(QObject::tr("Minimum recording time (s)"));
    use(QObject::tr("Sample rate (Hz)"));
    use(QObject::tr("Channels"));
    use(QObject::tr("Sample format"));
    use(QObject::tr("Interaction"));
    use(QObject::tr("Hold-to-talk shortcut"));
    use(QObject::tr("Hands-free shortcut"));
    use(QObject::tr("Press and hold the left mouse button in a text field to talk"));
    use(QObject::tr("Show a voice hint when a text field gains focus"));
    use(QObject::tr("Advanced Settings"));
    use(QObject::tr("Runtime"));
    use(QObject::tr("Recognition timeout (s)"));
    use(QObject::tr("Storage"));
    use(QObject::tr("Recordings directory"));
    use(QObject::tr("Save streaming debug recordings"));
    use(QObject::tr("Space"));
    use(QObject::tr("None"));
    use(QObject::tr("Left Ctrl"));
    use(QObject::tr("Right Ctrl"));
    use(QObject::tr("Left Alt"));
    use(QObject::tr("Right Alt"));
    use(QObject::tr("Right Alt + Right Ctrl"));
    use(QObject::tr("Left Shift"));
    use(QObject::tr("Right Shift"));
    use(QObject::tr("Left Super"));
    use(QObject::tr("Right Super"));
    // Combobox display values set in EchoFlowSettings::populateComboBoxes.
    use(QObject::tr("System default"));
    use(QObject::tr("System microphone"));
    use(QObject::tr("Follow system language"));
    use(QObject::tr("English"));
    use(QObject::tr("Chinese"));
    use(QObject::tr("Spanish"));
    use(QObject::tr("Portuguese"));
    use(QObject::tr("French"));
    use(QObject::tr("Italian"));
}

}  // namespace echoflow
