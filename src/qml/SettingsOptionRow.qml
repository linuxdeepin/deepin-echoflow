// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.deepin.dtk 1.0 as D
import org.deepin.dtk.private 1.0 as P

Item {
    id: root
    required property var bridge
    required property string optionKey
    required property string title
    property string description: ""
    property int revision: 0
    property bool modelAvailable: true
    property bool toggle: false
    property bool compact: false
    property bool showDivider: true
    property string editorType: "combo"
    property bool capturePending: false
    property bool capturePreparing: false
    property bool captureFallback: false
    property int fallbackRevision: 0
    property bool checkingSystem: false
    property string captureError: ""
    property string conflictShortcut: ""
    property string conflictOtherKey: ""
    property string conflictSystemName: ""
    readonly property bool darkTheme: D.DTK.themeType === D.ApplicationHelper.DarkType
    property color accent: D.DTK.palette.highlight
    readonly property bool conflictVisible: conflictShortcut.length > 0
    readonly property string shownShortcutLabel: conflictVisible ? bridge.shortcutLabel(conflictShortcut) : selectedShortcutLabel
    readonly property string selectedShortcutLabel: {
        if (!bridge || revision < 0) return ""
        const selected = bridge.value(optionKey)
        const available = bridge.choices(optionKey)
        for (let i = 0; i < available.length; ++i) {
            if (available[i].key === selected) return available[i].label
        }
        return String(selected)
    }
    function startShortcutCapture() {
        captureError = ""
        if (!bridge.beginShortcutCapture(optionKey)) {
            captureFallback = true
            return
        }
        captureFallback = false
        capturePreparing = bridge.shortcutCapturePreparing(optionKey)
        capturePending = true
        Qt.callLater(function() {
            if (root.capturePending && !root.checkingSystem) captureEditor.forceActiveFocus()
        })
        captureTimeout.restart()
    }
    property int rowHeight: Math.max(compact ? 40 : (description.length > 0 ? 50 : 42),
                                     optionLabels.implicitHeight + 10)
    implicitHeight: rowHeight + (conflictVisible ? 28 : 0)
    Layout.fillWidth: true

    Rectangle {
        objectName: root.optionKey.split(".").pop() + "ConflictBackground"
        visible: root.conflictVisible
        anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
        anchors.leftMargin: 4; anchors.rightMargin: 4; anchors.topMargin: 2
        height: root.rowHeight - 2
        radius: 6
        color: root.darkTheme ? Qt.rgba(0.95, 0.22, 0.2, 0.2) : "#fbe2e2"
        border.color: root.darkTheme ? "#a85d5d" : "#eaa6a6"
        border.width: 1
    }

    RowLayout {
        id: rowLayout
        anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
        height: root.rowHeight
        anchors.leftMargin: 14; anchors.rightMargin: 8
        spacing: 10

    ColumnLayout {
        id: optionLabels
        Layout.fillWidth: true
        spacing: 1
        D.Label {
            objectName: "settingsOptionTitle"
            text: root.title; font: D.DTK.fontManager.t6; color: root.darkTheme ? "#e5e9ef" : "#40464e"
            elide: Text.ElideRight; Layout.fillWidth: true
        }
        D.Label {
            visible: root.description.length > 0
            text: root.description; font: D.DTK.fontManager.t10; color: root.darkTheme ? "#aeb5bd" : "#9ba1a9"
            elide: Text.ElideRight; Layout.fillWidth: true
        }
    }

    D.Switch {
        objectName: root.optionKey === "basic.polish.enabled" ? "polishEnabledSwitch" : root.optionKey.split(".").pop() + "Switch"
        visible: root.toggle
        enabled: root.modelAvailable
        checked: root.bridge && root.revision >= 0 ? root.bridge.value(root.optionKey) : false
        onToggled: root.bridge.setValue(root.optionKey, checked)

    }

    SpinBox {
        visible: !root.toggle && root.editorType === "spin"
        Layout.preferredWidth: 105
        implicitHeight: 26
        from: root.optionKey === "advanced.runtime.asr_timeout_seconds" ? 10 : 100
        to: root.optionKey === "advanced.runtime.asr_timeout_seconds" ? 3600 : 4000
        stepSize: root.optionKey === "advanced.runtime.asr_timeout_seconds" ? 10 : 100
        value: root.bridge && root.revision >= 0 ? Number(root.bridge.value(root.optionKey)) : 0
        onValueModified: root.bridge.setValue(root.optionKey, value)
    }

    TextField {
        visible: !root.toggle && root.editorType === "text"
        Layout.preferredWidth: 180; implicitHeight: 26
        font: D.DTK.fontManager.t10
        text: root.bridge && root.revision >= 0 ? String(root.bridge.value(root.optionKey)) : ""
        onEditingFinished: root.bridge.setValue(root.optionKey, text)
    }

    Item {
        id: shortcutCapture
        objectName: root.optionKey.split(".").pop() + "ShortcutCapture"
        visible: !root.toggle && root.editorType === "shortcut"
        Layout.preferredWidth: root.captureFallback && !root.capturePending && !root.conflictVisible ? fallbackControls.implicitWidth
                               : root.capturePending ? capturePrompt.implicitWidth : keyLabels.implicitWidth
        Layout.preferredHeight: Math.max(keyLabels.implicitHeight, capturePrompt.implicitHeight, fallbackControls.implicitHeight)
        implicitWidth: Layout.preferredWidth
        implicitHeight: Layout.preferredHeight
        Accessible.role: Accessible.EditableText
        Accessible.name: root.title
        Accessible.description: root.capturePending ? capturePrompt.text : root.shownShortcutLabel
        Row {
            id: keyLabels
            objectName: root.optionKey.split(".").pop() + "ShortcutLabel"
            property string text: root.shownShortcutLabel
            anchors.centerIn: parent
            visible: !root.capturePending && (!root.captureFallback || root.conflictVisible)
            spacing: 4
            Repeater {
                model: root.shownShortcutLabel.split(" + ")
                P.KeySequenceLabel {
                    text: modelData
                }
            }
        }
        D.Label {
            id: capturePrompt
            objectName: root.optionKey.split(".").pop() + "CapturePrompt"
            anchors.centerIn: parent
            visible: root.capturePending
            text: root.checkingSystem ? qsTr("Checking system shortcuts...")
                  : root.capturePreparing ? qsTr("Preparing keyboard capture...")
                  : qsTr("Please re-enter the shortcut")
            font: D.DTK.fontManager.t7
            color: root.captureError.length ? "#d34d4d" : palette.placeholderText
        }
        Row {
            id: fallbackControls
            visible: root.captureFallback && !root.capturePending && !root.conflictVisible
            anchors.centerIn: parent
            spacing: 4
            D.ComboBox {
                id: fallbackPicker
                objectName: root.optionKey.split(".").pop() + "FallbackPicker"
                implicitWidth: 160; implicitHeight: 28
                model: root.bridge && root.revision >= 0 ? root.bridge.choices(root.optionKey) : []
                textRole: "label"; valueRole: "key"
                currentIndex: {
                    const unusedRevision = root.fallbackRevision
                    const selected = root.bridge.value(root.optionKey)
                    for (let i = 0; i < model.length; ++i) if (String(model[i].key) === String(selected)) return i
                    return -1
                }
                onActivated: function(index) { if (index >= 0) root.bridge.chooseShortcut(root.optionKey, currentValue) }
            }
            Button {
                objectName: root.optionKey.split(".").pop() + "CustomShortcut"
                text: qsTr("Custom")
                implicitHeight: 28
                onClicked: customShortcutDialog.open()
            }
            Button {
                objectName: root.optionKey.split(".").pop() + "CaptureRetry"
                text: qsTranslate("OnboardingDialog", "Retry")
                implicitHeight: 28
                onClicked: root.startShortcutCapture()
            }
        }
        TextInput {
            id: captureEditor
            objectName: root.optionKey.split(".").pop() + "CaptureInput"
            visible: true
            width: 1; height: 1
            opacity: 0.01
            readOnly: false
            focus: root.capturePending && !root.checkingSystem
            inputMethodHints: Qt.ImhNoPredictiveText | Qt.ImhNoAutoUppercase
            activeFocusOnTab: false
            Keys.onPressed: function(event) {
                if (event.key === Qt.Key_Escape && root.capturePending) {
                    root.bridge.cancelShortcutCapture(root.optionKey)
                    root.capturePending = false
                    root.capturePreparing = false
                    captureTimeout.stop()
                } else if ((event.key === Qt.Key_Backspace || event.key === Qt.Key_Delete) && root.capturePending) {
                    root.bridge.applyShortcutCapture(root.optionKey, "none")
                }
                event.accepted = true
            }
            onActiveFocusChanged: {
                if (!activeFocus && root.capturePending && !root.checkingSystem) {
                    root.bridge.cancelShortcutCapture(root.optionKey)
                    root.capturePending = false
                    root.capturePreparing = false
                    captureTimeout.stop()
                }
            }
        }
        MouseArea {
            id: captureMouse
            anchors.fill: parent
            enabled: !root.captureFallback || root.capturePending || root.conflictVisible
            hoverEnabled: true
            cursorShape: Qt.PointingHandCursor
            onClicked: {
                root.captureError = ""
                if (root.capturePending) {
                    root.bridge.cancelShortcutCapture(root.optionKey)
                    root.capturePending = false
                    root.capturePreparing = false
                    root.checkingSystem = false
                    captureTimeout.stop()
                } else {
                    root.startShortcutCapture()
                }
            }
        }
        ToolTip.visible: (root.captureError.length > 0 && !root.conflictVisible) || (captureMouse.containsMouse && root.capturePending)
        ToolTip.text: root.captureError.length > 0 ? root.captureError
                      : root.checkingSystem ? qsTr("Checking system shortcuts...")
                      : root.capturePreparing ? qsTr("Preparing keyboard capture...")
                      : qsTr("Press a shortcut; Backspace clears")
        ToolTip.delay: 0
        Timer {
            id: captureTimeout
            interval: 10000
            onTriggered: {
                root.bridge.cancelShortcutCapture(root.optionKey)
                root.capturePending = false
                root.capturePreparing = false
                root.checkingSystem = false
            }
        }
        Timer {
            id: errorTimeout
            interval: 3500
            onTriggered: root.captureError = ""
        }
        Connections {
            target: root.bridge
            function onShortcutCaptureFinished(key, accepted, message) {
                if (key !== root.optionKey) return
                captureTimeout.stop()
                root.capturePending = false
                root.capturePreparing = false
                root.checkingSystem = false
                root.captureError = message
                root.fallbackRevision++
                if (message.length > 0) errorTimeout.start()
            }
            function onShortcutCaptureReady(key) {
                if (key === root.optionKey) root.capturePreparing = false
            }
            function onShortcutCaptureUnavailable(key) {
                if (key === root.optionKey) root.captureFallback = true
            }
            function onShortcutConflict(key, shortcutId, otherKey) {
                if (key !== root.optionKey) return
                root.conflictShortcut = shortcutId
                root.conflictOtherKey = otherKey
                root.conflictSystemName = ""
            }
            function onSystemShortcutCheckStarted(key) {
                if (key !== root.optionKey) return
                root.checkingSystem = true
                root.capturePending = true
                captureTimeout.restart()
            }
            function onSystemShortcutConflict(key, shortcutId, name) {
                if (key !== root.optionKey) return
                root.conflictShortcut = shortcutId
                root.conflictOtherKey = ""
                root.conflictSystemName = name
            }
            function onShortcutConflictCleared(key) {
                if (key !== root.optionKey) return
                root.conflictShortcut = ""
                root.conflictOtherKey = ""
                root.conflictSystemName = ""
                root.captureError = ""
            }
        }
    }

    D.ComboBox {
        id: combo
        objectName: root.optionKey.split(".").pop() + "Picker"
        visible: !root.toggle && root.editorType !== "spin" && root.editorType !== "text" && root.editorType !== "shortcut"
        Layout.preferredWidth: 160
        implicitHeight: 28
        flat: true
        font: D.DTK.fontManager.t6
        model: root.bridge && root.revision >= 0 ? root.bridge.choices(root.optionKey) : []
        textRole: "label"
        valueRole: "key"
        currentIndex: {
            const choices = model
            const selected = root.bridge && root.revision >= 0 ? root.bridge.value(root.optionKey) : ""
            for (let i = 0; i < choices.length; ++i) if (String(choices[i].key) === String(selected)) return i
            return choices.length ? 0 : -1
        }
        onActivated: function(index) { if (index >= 0) root.bridge.setValue(root.optionKey, currentValue) }
    }
    }
    Dialog {
        id: customShortcutDialog
        objectName: root.optionKey.split(".").pop() + "CustomDialog"
        parent: Overlay.overlay
        anchors.centerIn: parent
        modal: true
        width: Math.min(440, parent ? parent.width - 32 : 440)
        title: qsTr("Custom shortcut")
        onOpened: { customShortcutText.text = ""; customShortcutError.visible = false; customShortcutText.forceActiveFocus() }
        contentItem: ColumnLayout {
            spacing: 10
            Label {
                text: qsTr("Enter the key names, including left or right modifiers.")
                wrapMode: Text.WordWrap; Layout.fillWidth: true
            }
            TextField {
                id: customShortcutText
                objectName: root.optionKey.split(".").pop() + "CustomText"
                placeholderText: qsTr("For example: Left Ctrl + F")
                Layout.fillWidth: true
                onTextChanged: customShortcutError.visible = false
            }
            Label {
                id: customShortcutError
                objectName: root.optionKey.split(".").pop() + "CustomError"
                visible: false; color: "#c53535"
                text: qsTr("Enter a valid shortcut with left or right modifier keys.")
                wrapMode: Text.WordWrap; Layout.fillWidth: true
            }
            RowLayout {
                Layout.alignment: Qt.AlignRight
                Button { text: qsTr("Cancel"); onClicked: customShortcutDialog.close() }
                Button {
                    objectName: root.optionKey.split(".").pop() + "CustomApply"
                    text: qsTr("Apply")
                    onClicked: {
                        if (root.bridge.chooseShortcutText(root.optionKey, customShortcutText.text))
                            customShortcutDialog.close()
                        else customShortcutError.visible = true
                    }
                }
            }
        }
    }

    Row {
        objectName: root.optionKey.split(".").pop() + "ConflictMessage"
        visible: root.conflictVisible
        anchors.right: parent.right; anchors.rightMargin: 10
        anchors.top: rowLayout.bottom
        height: 28
        spacing: 3
        D.Label { text: qsTr("This shortcut conflicts with"); font: D.DTK.fontManager.t10; anchors.verticalCenter: parent.verticalCenter }
        D.Label {
            objectName: root.optionKey.split(".").pop() + "ConflictName"
            text: "[" + (root.conflictSystemName.length ? root.conflictSystemName
                          : root.conflictOtherKey === "basic.interaction.keyboard_hold"
                            ? qsTranslate("Settings", "Hold-to-talk mode")
                            : qsTranslate("Settings", "Hands-free mode")) + "]"
            color: "#d32424"; font: D.DTK.fontManager.t10; anchors.verticalCenter: parent.verticalCenter
        }
        D.Label { text: qsTr(". Click"); font: D.DTK.fontManager.t10; anchors.verticalCenter: parent.verticalCenter }
        D.Label {
            objectName: root.optionKey.split(".").pop() + "ConflictCancel"
            text: qsTr("Cancel"); color: root.accent; font: D.DTK.fontManager.t10; anchors.verticalCenter: parent.verticalCenter
            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.bridge.cancelShortcutConflict(root.optionKey) }
        }
        D.Label { visible: !root.conflictSystemName.length; text: qsTr("or"); font: D.DTK.fontManager.t10; anchors.verticalCenter: parent.verticalCenter }
        D.Label {
            objectName: root.optionKey.split(".").pop() + "ConflictReplace"
            visible: !root.conflictSystemName.length
            text: qsTr("Replace"); color: root.accent; font: D.DTK.fontManager.t10; anchors.verticalCenter: parent.verticalCenter
            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.bridge.replaceShortcutConflict(root.optionKey) }
        }
    }
    Rectangle {
        objectName: root.optionKey.split(".").pop() + "Divider"
        anchors.left: parent.left; anchors.right: parent.right; anchors.top: rowLayout.bottom
        anchors.leftMargin: 10; anchors.rightMargin: 10
        visible: !root.conflictVisible && root.showDivider
        height: 1; color: root.darkTheme ? Qt.rgba(1, 1, 1, 0.1) : "#0d000000"
    }
}
