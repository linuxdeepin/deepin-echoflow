// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.deepin.dtk 1.0 as D
import org.deepin.dtk.style 1.0 as DS

Item {
    id: root
    required property var bridge
    required property var card
    property int progressRevision: 0
    property bool selected: false
    required property color accent
    signal choose()
    signal requestUninstall(string modelId)

    onProgressRevisionChanged: {
        if (root.bridge && root.card && root.card.id)
            root.card = root.bridge.modelInfo(String(root.card.id))
    }
    Layout.fillWidth: true
    implicitHeight: Math.max(50, modelLabels.implicitHeight + 10)

    readonly property bool darkTheme: D.DTK.themeType === D.ApplicationHelper.DarkType
    readonly property bool smallModel: String(card.id).indexOf("0.6b") >= 0
    readonly property string modelTitle: String(card.name).replace(/ \(.*\)$/, "")
    readonly property var modelSizes: ({
        "qwen3-asr-0.6b": "631 MB",
        "qwen3-asr-1.7b": "1.61 GB",
        "qwen3-0.6b": "397 MB",
        "qwen3-1.7b": "1.11 GB"
    })
    readonly property string modelSize: modelSizes[String(card.id)] || ""
    readonly property string modelDescription: smallModel
        ? qsTr("About %1, recommended").arg(modelSize)
        : qsTr("About %1, better quality").arg(modelSize)

    Rectangle {
        anchors.fill: parent
        color: rowMouse.containsMouse ? (root.darkTheme ? Qt.rgba(1, 1, 1, 0.06) : "#f8fafc") : "transparent"
    }
    MouseArea {
        id: rowMouse
        anchors.fill: parent
        z: 0
        hoverEnabled: true
        enabled: root.card.installed && !root.selected
        cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
        onClicked: root.choose()
    }
    RowLayout {
        z: 1
        anchors.fill: parent
        anchors.leftMargin: 14; anchors.rightMargin: 10
        spacing: 10

        Item {
            Layout.preferredWidth: 20; Layout.preferredHeight: 20
            Rectangle {
                objectName: "modelSelectionIndicator"
                anchors.centerIn: parent; width: 16; height: 16; radius: 8
                color: root.darkTheme ? "transparent" : "white"
                border.width: root.selected ? 2 : 1
                readonly property color selectionBorderColor: root.selected ? root.accent : "#b7bdc5"
                border.color: selectionBorderColor
            }
            Rectangle {
                objectName: "modelSelectionDot"
                visible: root.selected
                anchors.centerIn: parent
                width: 8; height: 8; radius: 4
                color: root.accent
            }
        }

        ColumnLayout {
            id: modelLabels
            Layout.fillWidth: true
            spacing: 1
            D.Label {
                text: root.modelTitle
                color: root.darkTheme ? "#e5e9ef" : "#30353c"; font: D.DTK.fontManager.t6
                Layout.fillWidth: true; elide: Text.ElideRight
            }
            D.Label {
                visible: !root.card.downloading
                text: root.card.error.length ? root.card.error : root.modelDescription
                color: root.card.error.length ? "#dc7777" : (root.darkTheme ? "#aeb5bd" : "#9aa0a8")
                font: D.DTK.fontManager.t10
                Layout.fillWidth: true; elide: Text.ElideRight
            }
            RowLayout {
                visible: root.card.downloading
                Layout.fillWidth: true
                spacing: 8
                D.ProgressBar {
                    id: downloadProgress
                    objectName: "downloadProgressBar"
                    Layout.preferredWidth: 270
                    Layout.maximumWidth: 270
                    Layout.fillWidth: true
                    implicitHeight: 10
                    // Keep the native rounded fill visible once bytes have arrived.
                    value: root.card.progressValue > 0 && width > 0
                           ? Math.max(root.card.progressValue, Math.min(1, height / width))
                           : root.card.progressValue
                    indeterminate: root.card.progressIndeterminate
                }
                D.Label {
                    objectName: "downloadProgressText"
                    text: root.card.progress
                    color: root.darkTheme ? "#aeb5bd" : "#9aa0a8"
                    font: D.DTK.fontManager.t10
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
            }
        }

        Rectangle {
            objectName: "modelActionButton"
            Layout.preferredWidth: root.card.downloading ? 68 : 50
            Layout.preferredHeight: 30
            radius: DS.Style.control.radius
            opacity: root.card.installed && !root.card.canUninstall && !root.card.downloading ? 0.45 : 1
            color: root.darkTheme ? (downloadMouse.containsMouse ? "#454b54" : "#343941")
                                  : (root.card.installed ? "#fffafa" : (downloadMouse.containsMouse ? "#edf4ff" : "#f7f8fa"))
            border.width: 1
            border.color: root.darkTheme ? "#505861" : (root.card.installed ? "#f4e4e4" : "#e2e5e9")
            D.Label {
                anchors.centerIn: parent
                text: root.card.downloading ? qsTr("Cancel download") : (root.card.installed ? qsTr("Uninstall") : qsTr("Download"))
                color: root.card.installed ? "#d77b7b" : (root.darkTheme ? "#e1e6ec" : "#505761")
                font: D.DTK.fontManager.t8
            }
            MouseArea {
                id: downloadMouse
                anchors.fill: parent; hoverEnabled: true
                enabled: root.card.downloading || !root.card.installed || root.card.canUninstall
                cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                z: 2
                onClicked: {
                    if (root.card.downloading) root.bridge.modelAction(root.card.id, "cancel")
                    else if (root.card.installed) root.requestUninstall(root.card.id)
                    else root.bridge.modelAction(root.card.id, "download")
                }
            }
        }
    }

    Rectangle {
        anchors.left: parent.left
        anchors.leftMargin: 10
        anchors.right: parent.right
        anchors.rightMargin: 10
        anchors.bottom: parent.bottom
        height: 1
        color: root.darkTheme ? Qt.rgba(1, 1, 1, 0.1) : "#f0f1f3"
        z: 3
    }
}
