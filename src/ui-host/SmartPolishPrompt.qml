// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.deepin.dtk 1.0 as D
import org.deepin.dtk.style 1.0 as DS

D.DialogWindow {
    id: prompt
    objectName: "smartPolishPrompt"
    width: 400
    height: 148
    modality: Qt.ApplicationModal
    visible: false
    title: ""
    readonly property color accentColor: D.DTK.palette.highlight

    header: D.DialogTitleBar {
        Image {
            objectName: "smartPolishPromptIcon"
            anchors.left: parent.left
            anchors.leftMargin: 10
            anchors.verticalCenter: parent.verticalCenter
            width: 20
            height: 20
            source: "qrc:/icons/deepin-echoflow.svg"
            fillMode: Image.PreserveAspectFit
        }
    }

    ColumnLayout {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: actions.top
        anchors.leftMargin: 10
        anchors.rightMargin: 10
        anchors.bottomMargin: 16
        height: implicitHeight
        spacing: 2

        D.Label {
            objectName: "smartPolishPromptTitle"
            Layout.alignment: Qt.AlignHCenter | Qt.AlignTop
            Layout.fillHeight: false
            text: qsTr("Enable Smart Polish")
            font: D.DTK.fontManager.t5
        }
        D.Label {
            objectName: "smartPolishPromptDescription"
            Layout.alignment: Qt.AlignHCenter | Qt.AlignTop
            Layout.fillWidth: true
            Layout.fillHeight: false
            horizontalAlignment: Text.AlignHCenter
            wrapMode: Text.WordWrap
            text: qsTr("Intelligently handles spoken fillers like ‘uh’ and ‘um’.")
            font: D.DTK.fontManager.t8
            opacity: 0.7
        }
    }

    RowLayout {
        id: actions
        objectName: "smartPolishPromptActions"
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        // DialogWindow insets its content by contentHMargin. Compensate so
        // the visible button-to-window side gap is exactly six pixels.
        anchors.leftMargin: 6 - DS.Style.dialogWindow.contentHMargin
        anchors.rightMargin: 6 - DS.Style.dialogWindow.contentHMargin
        anchors.bottomMargin: 6
        height: implicitHeight
        spacing: 6

        D.Button {
            objectName: "smartPolishDontRemindButton"
            Layout.fillWidth: true
            Layout.preferredHeight: 36
            text: qsTr("Don't remind me")
            font: D.DTK.fontManager.t8
            onClicked: {
                smartPolishPromptController.dontRemindAgain()
                prompt.close()
            }
        }
        D.WarningButton {
            id: enableButton
            objectName: "smartPolishEnableButton"
            Layout.fillWidth: true
            Layout.preferredHeight: 36
            text: qsTr("Enable now")
            font: D.DTK.fontManager.t8
            contentItem: D.Label {
                objectName: "smartPolishEnableLabel"
                text: enableButton.text
                font: enableButton.font
                color: prompt.accentColor
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
            }
            onClicked: {
                smartPolishPromptController.enablePolishing()
                prompt.close()
            }
        }
    }
}
