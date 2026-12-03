// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

import QtQuick 2.15
import QtQuick.Controls 2.15
import QtQuick.Layouts 1.15
import QtQuick.Window 2.15
import org.deepin.dtk 1.0 as D

Window {
    id: prompt
    objectName: "smartPolishPrompt"
    flags: Qt.Dialog | Qt.FramelessWindowHint
    color: "transparent"
    width: 360
    height: 128
    modality: Qt.ApplicationModal
    visible: false
    title: ""

    Rectangle {
        anchors.fill: parent
        radius: 12
        color: D.DTK.themeType === D.ApplicationHelper.DarkType ? "#252d35" : "#d5e8f6"
        border.width: 1
        border.color: D.DTK.themeType === D.ApplicationHelper.DarkType ? "#526272" : "#c1d7e8"

        Image {
            objectName: "smartPolishPromptIcon"
            x: 12
            y: 12
            width: 18
            height: 18
            source: "qrc:/icons/deepin-echoflow.svg"
            fillMode: Image.PreserveAspectFit
            smooth: true
        }

        Item {
            objectName: "smartPolishPromptClose"
            anchors.top: parent.top
            anchors.right: parent.right
            anchors.topMargin: 10
            anchors.rightMargin: 12
            width: 18
            height: 18
            Accessible.role: Accessible.Button
            Accessible.name: qsTr("Close")
            Rectangle {
                anchors.centerIn: parent
                width: 14
                height: 2
                radius: 1
                rotation: 45
                color: D.DTK.themeType === D.ApplicationHelper.DarkType ? "#e5e9ed" : "#444b52"
            }
            Rectangle {
                anchors.centerIn: parent
                width: 14
                height: 2
                radius: 1
                rotation: -45
                color: D.DTK.themeType === D.ApplicationHelper.DarkType ? "#e5e9ed" : "#444b52"
            }
            MouseArea {
                anchors.fill: parent
                cursorShape: Qt.PointingHandCursor
                onClicked: prompt.close()
            }
        }

        ColumnLayout {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.leftMargin: 16
            anchors.rightMargin: 16
            anchors.topMargin: 44
            spacing: 2

            Label {
                objectName: "smartPolishPromptTitle"
                Layout.alignment: Qt.AlignHCenter | Qt.AlignTop
                Layout.fillHeight: false
                text: qsTr("Enable Smart Polish")
                font.pixelSize: 14
                color: D.DTK.themeType === D.ApplicationHelper.DarkType ? "#f3f6fa" : "#17191c"
            }
            Label {
                objectName: "smartPolishPromptDescription"
                Layout.alignment: Qt.AlignHCenter | Qt.AlignTop
                Layout.fillWidth: true
                Layout.fillHeight: false
                horizontalAlignment: Text.AlignHCenter
                wrapMode: Text.WordWrap
                text: qsTr("Intelligently handles spoken fillers like ‘uh’ and ‘um’.")
                font.pixelSize: 11
                color: D.DTK.themeType === D.ApplicationHelper.DarkType ? "#c8d0d8" : "#58636d"
            }
        }

        RowLayout {
            id: actions
            objectName: "smartPolishPromptActions"
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            anchors.leftMargin: 7
            anchors.rightMargin: 7
            anchors.bottomMargin: 7
            height: 28
            spacing: 5

            D.Button {
                objectName: "smartPolishDontRemindButton"
                Layout.fillWidth: true
                Layout.fillHeight: true
                text: qsTr("Don't remind me")
                font.pixelSize: 11
                onClicked: {
                    smartPolishPromptController.dontRemindAgain()
                    prompt.close()
                }
            }
            D.RecommandButton {
                objectName: "smartPolishEnableButton"
                Layout.fillWidth: true
                Layout.fillHeight: true
                text: qsTr("Enable now")
                font.pixelSize: 11
                highlighted: true
                onClicked: {
                    smartPolishPromptController.enablePolishing()
                    prompt.close()
                }
            }
        }
    }
}
