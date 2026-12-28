// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later
import QtQuick
import QtQuick.Window
import QtQuick.Controls
import QtQuick.Layouts
import org.deepin.dtk 1.0 as D
import org.deepin.dtk.style 1.0 as DS

D.ApplicationWindow {
    id: settingsWindow
    objectName: "echoFlowSettingsWindow"
    required property var settingsBridge
    visible: false
    width: 800
    height: 600
    minimumWidth: 760
    minimumHeight: 560
    title: qsTr("EchoFlow Settings")
    color: "transparent"
    D.DWindow.enabled: true
    flags: Qt.Window | Qt.WindowCloseButtonHint | Qt.WindowTitleHint | Qt.WindowMinimizeButtonHint
    property int currentPage: 0
    property alias splitterX: splitter.x
    property int revision: 0
    property int modelProgressRevision: 0
    property var asrModels: settingsBridge ? settingsBridge.models(false) : []
    property var polishModels: settingsBridge ? settingsBridge.models(true) : []
    property string currentModel: settingsBridge ? settingsBridge.value("basic.model.model_name") : ""
    property string currentPolishModel: settingsBridge ? settingsBridge.value("basic.polish.model_name") : ""

    readonly property bool darkTheme: D.DTK.themeType === D.ApplicationHelper.DarkType
    readonly property color accent: D.DTK.palette.highlight
    readonly property color cardColor: darkTheme ? Qt.rgba(1, 1, 1, 0.05) : "#ffffff"
    readonly property color sidebarColor: darkTheme ? Qt.rgba(0.063, 0.063, 0.063, 0.8)
                                                   : Qt.rgba(0.91, 0.95, 0.99, 0.95)
    readonly property color pageColor: darkTheme
                                       ? Qt.rgba(0.094, 0.094, 0.094, 0.85)
                                       : Qt.rgba(0.97, 0.97, 0.97, 0.95)
    readonly property color dividerColor: "#cfd5dc"

    function headingFont() {
        const result = D.DTK.fontManager.t5
        result.bold = true
        return result
    }

    function setSplitterPosition(position) {
        const maxX = Math.max(0, body.width - 521)
        splitter.x = Math.max(0, Math.min(position, maxX))
    }

    onSplitterXChanged: {
        const maxX = Math.max(0, body.width - 521)
        if (splitter.x < 0) splitter.x = 0
        else if (splitter.x > maxX) splitter.x = maxX
    }
    onWidthChanged: {
        if (splitter.x > body.width - 521) splitter.x = Math.max(0, body.width - 521)
    }

    function requestModelUninstall(modelId) {
        uninstallDialog.modelId = modelId
        uninstallDialog.show()
        uninstallDialog.requestActivate()
    }

    D.DialogWindow {
        id: uninstallDialog
        objectName: "modelUninstallDialog"
        property string modelId: ""
        transientParent: settingsWindow
        modality: Qt.WindowModal
        header: D.DialogTitleBar {
            Image {
                anchors.left: parent.left; anchors.leftMargin: 10
                anchors.verticalCenter: parent.verticalCenter
                width: 20; height: 20
                source: "qrc:/icons/deepin-echoflow.svg"
                fillMode: Image.PreserveAspectFit
            }
        }
        width: 426
        minimumWidth: 400
        height: Math.max(176, uninstallContent.implicitHeight + uninstallActions.implicitHeight
                                 + DS.Style.dialogWindow.titleBarHeight + 10)
        minimumHeight: 176

        ColumnLayout {
            id: uninstallContent
            width: parent.width
            spacing: 8
            D.Label {
                objectName: "modelUninstallTitle"
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignHCenter
                font: D.DTK.fontManager.t5
                text: qsTranslate("echoflow::ModelRowWidget", "Uninstall model?")
                wrapMode: Text.WordWrap
            }
            D.Label {
                objectName: "modelUninstallMessage"
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignHCenter
                font: D.DTK.fontManager.t8
                opacity: 0.7
                text: qsTranslate("echoflow::ModelRowWidget", "This action cannot be undone.")
                wrapMode: Text.WordWrap
            }
            Item { Layout.preferredHeight: 10 }
        }
        RowLayout {
            id: uninstallActions
            objectName: "modelUninstallActions"
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            // DialogWindow insets its content by 10px; offset that inset so
            // the visible button-to-window boundary is exactly 6px.
            anchors.leftMargin: 6 - DS.Style.dialogWindow.contentHMargin
            anchors.rightMargin: 6 - DS.Style.dialogWindow.contentHMargin
            anchors.bottomMargin: 6
            height: implicitHeight
            spacing: 6
            D.Button {
                objectName: "modelUninstallCancel"
                Layout.fillWidth: true; Layout.preferredWidth: 1
                text: qsTr("Cancel")
                onClicked: uninstallDialog.close()
            }
            D.WarningButton {
                objectName: "modelUninstallConfirm"
                Layout.fillWidth: true; Layout.preferredWidth: 1
                text: qsTr("Uninstall")
                onClicked: {
                    const modelId = uninstallDialog.modelId
                    uninstallDialog.close()
                    settingsWindow.settingsBridge.modelAction(modelId, "uninstallConfirmed")
                }
            }
        }
    }

    Connections {
        target: settingsWindow.settingsBridge
        function onModelsChanged() {
            settingsWindow.revision++
            settingsWindow.asrModels = settingsWindow.settingsBridge.models(false)
            settingsWindow.polishModels = settingsWindow.settingsBridge.models(true)
        }
        function onModelProgressChanged() {
            settingsWindow.modelProgressRevision++
        }
        function onValuesChanged() {
            settingsWindow.revision++
            settingsWindow.currentModel = settingsWindow.settingsBridge.value("basic.model.model_name")
            settingsWindow.currentPolishModel = settingsWindow.settingsBridge.value("basic.polish.model_name")
        }
    }

    D.StyledBehindWindowBlur {
        objectName: "settingsWindowBlur"
        anchors.fill: parent
        control: settingsWindow
        blendColor: valid
                    ? DS.Style.control.selectColor(settingsWindow.palette.window,
                                                   Qt.rgba(1, 1, 1, 0.8), Qt.rgba(0.06, 0.06, 0.06, 0.8))
                    : DS.Style.control.selectColor(undefined, DS.Style.behindWindowBlur.lightNoBlurColor,
                                                   DS.Style.behindWindowBlur.darkNoBlurColor)
    }

    Item {
        id: titleBar
        objectName: "settingsTitleBar"
        anchors.left: parent.left
        anchors.right: parent.right
        height: 40
        z: 20

        MouseArea {
            anchors.fill: parent
            acceptedButtons: Qt.LeftButton
            onPressed: settingsWindow.startSystemMove()
        }
        Image {
            x: 9
            anchors.verticalCenter: parent.verticalCenter
            width: 32; height: 32
            source: "qrc:/icons/deepin-echoflow.svg"
            fillMode: Image.PreserveAspectFit
        }
        D.Label {
            objectName: "settingsTitleBarBreadcrumb"
            x: splitter.x + 60
            width: Math.max(0, titleButtons.x - x - 8)
            anchors.verticalCenter: parent.verticalCenter
            text: settingsWindow.currentPage === 0 ? qsTr("Voice Input") : qsTr("Smart Polish")
            color: settingsWindow.accent
            opacity: 0.5
            font: D.DTK.fontManager.t6
            elide: Text.ElideRight
        }
        Row {
            id: titleButtons
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            D.WindowButton {
                objectName: "settingsMinimizeButton"
                width: DS.Style.windowButton.width; height: titleBar.height
                hoverEnabled: true
                icon.name: "window_minimize"
                onClicked: settingsWindow.showMinimized()
            }
            D.WindowButton {
                objectName: "settingsCloseButton"
                width: DS.Style.windowButton.width; height: titleBar.height
                hoverEnabled: true
                icon.name: "window_close"
                onClicked: settingsWindow.close()
            }
        }
    }

    Rectangle {
        anchors.fill: parent
        color: "transparent"
        border.color: settingsWindow.darkTheme ? "#45494f" : "#cfd3d8"
        border.width: 1
        z: 10
    }

    Item {
        id: body
        objectName: "settingsBody"
        anchors.fill: parent

        Rectangle {
            objectName: "settingsSidebar"
            x: 0; y: 0; width: splitter.x; height: parent.height
            visible: width > 20
            clip: true
            color: settingsWindow.sidebarColor
            ColumnLayout {
                anchors.fill: parent
                anchors.leftMargin: 10; anchors.rightMargin: 10
                anchors.topMargin: 50; anchors.bottomMargin: 10
                spacing: 0

                Repeater {
                    objectName: "settingsNavigation"
                    model: 2
                    delegate: Item {
                        id: navItem
                        required property int index
                        Layout.fillWidth: true; Layout.preferredHeight: 30
                        property bool active: settingsWindow.currentPage === index
                        readonly property color iconColor: settingsWindow.darkTheme ? "#d2d7de" : "#525a64"
                        Rectangle {
                            anchors.fill: parent; radius: 7
                            color: navItem.active ? (settingsWindow.darkTheme ? "#414852" : "#cbd4df")
                                   : navMouse.containsMouse ? (settingsWindow.darkTheme ? "#343b44" : "#dce8f5") : "transparent"
                        }
                        RowLayout {
                            anchors.fill: parent; anchors.leftMargin: 8; spacing: 4
                            D.DciIcon {
                                objectName: "settingsNavigationIcon" + navItem.index
                                Layout.preferredWidth: 16; Layout.preferredHeight: 16
                                sourceSize: Qt.size(16, 16)
                                name: navItem.index === 0 ? "voice_input" : "sidebar_smart_polish"
                                theme: D.DTK.themeType
                                palette.foreground: navItem.iconColor
                            }
                            D.Label {
                                Layout.fillWidth: true
                                text: navItem.index === 0 ? qsTr("Voice Input") : qsTr("Smart Polish")
                                color: settingsWindow.darkTheme ? "#e5e9ef" : "#343a42"; font: D.DTK.fontManager.t6
                            }
                        }
                        MouseArea {
                            id: navMouse; anchors.fill: parent; hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: settingsWindow.currentPage = navItem.index
                        }
                    }
                }
                Item { Layout.fillHeight: true }

            }
        }

        Rectangle {
            objectName: "settingsPageBackground"
            x: splitter.x; y: 0
            width: Math.max(0, parent.width - x); height: parent.height
            color: settingsWindow.pageColor
        }

        Rectangle {
            id: splitter
            objectName: "settingsSidebarDivider"
            x: 180; y: 0; width: 0; height: parent.height
            color: "transparent"
        }
        MouseArea {
            id: splitterHandle
            objectName: "settingsSplitterHandle"
            x: splitter.x - width / 2; y: 0; width: 7; height: parent.height
            z: 5
            cursorShape: Qt.SizeHorCursor
            Rectangle {
                anchors.horizontalCenter: parent.horizontalCenter
                anchors.top: parent.top; anchors.bottom: parent.bottom
                width: splitterHandle.containsMouse || splitterHandle.pressed ? 2 : 1
                color: "transparent"
            }
            drag.target: splitter
            drag.axis: Drag.XAxis
            drag.minimumX: 110
            drag.maximumX: Math.max(0, body.width - 521)
        }

        ScrollView {
            id: pageScroll
            objectName: "settingsPageScroll"
            x: splitter.x; y: 50
            width: Math.max(0, parent.width - x); height: Math.max(0, parent.height - y)
            clip: true
            ScrollBar.vertical.policy: ScrollBar.AsNeeded

            ColumnLayout {
                width: pageScroll.availableWidth
                spacing: 0

                ColumnLayout {
                    Layout.leftMargin: 50; Layout.rightMargin: 50; Layout.fillWidth: true
                    spacing: 0
                    visible: settingsWindow.currentPage === 0

                    D.Label { text: qsTr("Add Models"); color: D.DTK.themeType === D.ApplicationHelper.DarkType ? "#e5e9ef" : "#2f343b"; font: settingsWindow.headingFont(); Layout.leftMargin: 10; Layout.bottomMargin: 10 }
                    Rectangle {
                        objectName: "recognitionModelCard"
                        Layout.fillWidth: true; implicitHeight: recognitionModels.implicitHeight
                        radius: 7; color: settingsWindow.cardColor
                        ColumnLayout {
                            id: recognitionModels
                            anchors.fill: parent; spacing: 0
                            Repeater {
                                model: settingsWindow.asrModels
                                delegate: ModelCard {
                                    required property int index
                                    required property var modelData
                                    accent: settingsWindow.accent
                                    progressRevision: settingsWindow.modelProgressRevision
                                    bridge: settingsWindow.settingsBridge; card: modelData
                                    onRequestUninstall: function(modelId) { settingsWindow.requestModelUninstall(modelId) }
                                    selected: modelData.id === settingsWindow.currentModel
                                    showBottomDivider: index < settingsWindow.asrModels.length - 1
                                    onChoose: {
                                        settingsWindow.settingsBridge.setValue("basic.model.model_name", modelData.id)
                                        settingsWindow.currentModel = modelData.id
                                    }
                                }
                            }
                        }
                    }

                    D.Label { text: qsTr("Input Methods"); color: D.DTK.themeType === D.ApplicationHelper.DarkType ? "#e5e9ef" : "#2f343b"; font: settingsWindow.headingFont(); Layout.leftMargin: 10; Layout.topMargin: 20; Layout.bottomMargin: 10 }
                    Rectangle {
                        objectName: "voiceOptionsCard"
                        Layout.fillWidth: true; implicitHeight: inputMethodRows.implicitHeight
                        radius: 7; color: settingsWindow.cardColor
                        ColumnLayout {
                            id: inputMethodRows
                            anchors.fill: parent; spacing: 0
                            SettingsOptionRow { accent: settingsWindow.accent;
                                bridge: settingsWindow.settingsBridge; revision: settingsWindow.revision
                                optionKey: "basic.interaction.keyboard_hold"
                                title: qsTr("Hold-to-talk mode")
                                description: qsTr("Hold to talk, release to finish")
                                editorType: "shortcut"; objectName: "holdShortcutRow"
                            }
                            SettingsOptionRow { accent: settingsWindow.accent;
                                bridge: settingsWindow.settingsBridge; revision: settingsWindow.revision
                                optionKey: "basic.interaction.keyboard_hands_free"
                                title: qsTr("Hands-free mode")
                                description: qsTr("Press once to start speaking, then press any key to finish")
                                editorType: "shortcut"; objectName: "handsFreeShortcutRow"
                            }
                            SettingsOptionRow { accent: settingsWindow.accent;
                                bridge: settingsWindow.settingsBridge; revision: settingsWindow.revision
                                optionKey: "basic.interaction.long_press_to_talk"
                                title: qsTr("Hold left mouse button")
                                description: qsTr("Hold the left mouse button to talk, release to finish")
                                toggle: true; objectName: "mouseHoldRow"; showDivider: false
                            }
                        }
                    }

                    D.Label { text: qsTr("Voice Status"); color: D.DTK.themeType === D.ApplicationHelper.DarkType ? "#e5e9ef" : "#2f343b"; font: settingsWindow.headingFont(); Layout.leftMargin: 10; Layout.topMargin: 20; Layout.bottomMargin: 10 }
                    Rectangle {
                        objectName: "voiceStatusCard"
                        Layout.fillWidth: true; implicitHeight: voiceStatusRows.implicitHeight
                        radius: 7; color: settingsWindow.cardColor
                        ColumnLayout {
                            id: voiceStatusRows
                            anchors.fill: parent; spacing: 0
                            SettingsOptionRow { accent: settingsWindow.accent;
                                bridge: settingsWindow.settingsBridge; revision: settingsWindow.revision
                                optionKey: "basic.recognition.language"
                                title: qsTr("Select recognition language")
                                compact: true
                            }
                            SettingsOptionRow { accent: settingsWindow.accent;
                                bridge: settingsWindow.settingsBridge; revision: settingsWindow.revision
                                optionKey: "basic.recording.source"
                                title: qsTr("Microphone selection")
                                compact: true; showDivider: false
                            }
                        }
                    }

                    Item { height: 20 }
                }

                ColumnLayout {
                    Layout.leftMargin: 50; Layout.rightMargin: 50; Layout.fillWidth: true
                    spacing: 0
                    visible: settingsWindow.currentPage === 1
                    D.Label {
                        objectName: "polishModelSectionTitle"
                        text: qsTr("Add Polish Model")
                        color: D.DTK.themeType === D.ApplicationHelper.DarkType ? "#e5e9ef" : "#2f343b"
                        font: settingsWindow.headingFont()
                        Layout.leftMargin: 10
                        Layout.bottomMargin: 4
                    }
                    D.Label {
                        objectName: "polishModelPrerequisiteHint"
                        text: qsTr("Download a polish model before enabling smart polish.")
                        color: settingsWindow.darkTheme ? "#aeb5bd" : "#8a9099"
                        font: D.DTK.fontManager.t8
                        Layout.leftMargin: 10
                        Layout.bottomMargin: 8
                    }
                    Rectangle {
                        objectName: "polishModelCard"
                        Layout.fillWidth: true; implicitHeight: polishModelsContent.implicitHeight + 2
                        radius: 7; color: settingsWindow.cardColor
                        ColumnLayout {
                            id: polishModelsContent
                            anchors.fill: parent; spacing: 0
                            SettingsOptionRow { accent: settingsWindow.accent;
                                bridge: settingsWindow.settingsBridge; revision: settingsWindow.revision; optionKey: "basic.polish.enabled"
                                modelAvailable: settingsWindow.polishModels.some(function(model) { return model.installed })
                                title: qsTr("Enable smart polish")
                                description: modelAvailable
                                    ? qsTr("After voice input, remove fillers such as “ah” and “um”.")
                                    : qsTr("Download a polish model to enable polishing.")
                                toggle: true; objectName: "polishEnabledRow"
                                showDivider: settingsWindow.polishModels.length > 0
                            }
                            Repeater {
                                model: settingsWindow.polishModels
                                delegate: ModelCard {
                                    required property int index
                                    required property var modelData
                                    accent: settingsWindow.accent
                                    progressRevision: settingsWindow.modelProgressRevision
                                    bridge: settingsWindow.settingsBridge; card: modelData
                                    onRequestUninstall: function(modelId) { settingsWindow.requestModelUninstall(modelId) }
                                    selected: modelData.id === settingsWindow.currentPolishModel
                                    showBottomDivider: index < settingsWindow.polishModels.length - 1
                                    onChoose: {
                                        settingsWindow.settingsBridge.setValue("basic.polish.model_name", modelData.id)
                                        settingsWindow.currentPolishModel = modelData.id
                                    }
                                }
                            }
                        }
                    }
                    D.Label { text: qsTr("Smart Text Organization"); color: D.DTK.themeType === D.ApplicationHelper.DarkType ? "#e5e9ef" : "#2f343b"; font: settingsWindow.headingFont(); Layout.leftMargin: 10; Layout.topMargin: 20; Layout.bottomMargin: 10 }
                    Rectangle {
                        objectName: "formattingOptionsCard"
                        Layout.fillWidth: true; implicitHeight: formattingRows.implicitHeight + 2
                        radius: 7; color: settingsWindow.cardColor
                        ColumnLayout {
                            id: formattingRows
                            anchors.fill: parent; spacing: 0
                            SettingsOptionRow { accent: settingsWindow.accent; bridge: settingsWindow.settingsBridge; revision: settingsWindow.revision; optionKey: "other.output.punctuation_mode"; title: settingsWindow.settingsBridge.displayName(optionKey) }
                            SettingsOptionRow { accent: settingsWindow.accent; bridge: settingsWindow.settingsBridge; revision: settingsWindow.revision; optionKey: "other.output.english_number_spacing"; title: settingsWindow.settingsBridge.displayName(optionKey); showDivider: false }
                        }
                    }
                }


            }
        }
    }
}