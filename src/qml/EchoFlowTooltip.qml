// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

import QtQuick 2.15
import QtQuick.Window 2.15
import QtQuick.Controls 2.15
import QtQuick.Shapes 1.15
import org.deepin.dtk 1.0 as D

// Compact capsule mirrors the microphone, live waveform, and elapsed time.
Window {
    id: root
    flags: Qt.ToolTip | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus
    color: "transparent"
    visible: false

    property string message: ""
    property string phase: "idle"
    property int targetX: 0
    property int targetY: 0
    property string pendingHidePhase: "idle"
    property string pendingHideMessage: ""
    readonly property color capsuleBackground: typeof theme !== "undefined" ? theme.capsuleBackground : "#232629"
    readonly property color capsuleBlend: Qt.rgba(capsuleBackground.r,
                                                   capsuleBackground.g,
                                                   capsuleBackground.b,
                                                   D.DTK.themeType === D.ApplicationHelper.DarkType ? 0.6 : 0.4)
    readonly property color capsuleOutsideBorder: D.DTK.themeType === D.ApplicationHelper.DarkType
                                                    ? Qt.rgba(0, 0, 0, 0.6)
                                                    : Qt.rgba(0, 0, 0, 0.1)
    readonly property color capsuleInsideBorder: D.DTK.themeType === D.ApplicationHelper.DarkType
                                                   ? Qt.rgba(1, 1, 1, 0.1)
                                                   : Qt.rgba(1, 1, 1, 0.2)
    readonly property color capsuleBorder: typeof theme !== "undefined" ? theme.capsuleBorder : "#3f4348"
    readonly property color capsuleText: typeof theme !== "undefined" ? theme.capsuleText : "#f4f6f8"
    readonly property color accent: typeof theme !== "undefined" ? theme.accent : "#0081ff"
    readonly property color accentText: typeof theme !== "undefined" ? theme.accentText : "white"

    readonly property bool idle: root.phase === "idle"
    readonly property bool recording: root.phase === "recording"
    readonly property bool transcribing: root.phase === "transcribing"
    readonly property bool cancelling: root.phase === "cancelling"
    readonly property bool isStatus: root.phase !== "idle" && root.phase !== "recording"
    readonly property bool isProgressState: root.transcribing || root.phase === "polishing"
    readonly property string statusIcon: root.phase === "microphone_busy" ? "microphone_disabled"
        : root.phase === "input_field_required" ? "input_field_trigger"
        : root.phase === "no_speech" ? "no_speech_detected"
        : root.phase === "recording_timeout" ? "recording_timeout" : ""

    width: capsule.width + 16
    height: capsule.height + 16

    function updatePosition() {
        root.x = targetX - Math.ceil(width / 2)
        root.y = targetY - capsule.height - 4
    }

    // Moving to another screen can update the status label's width limit.
    onWidthChanged: Qt.callLater(root.updatePosition)
    onHeightChanged: Qt.callLater(root.updatePosition)

    Timer {
        id: capsuleHideGraceTimer
        objectName: "capsuleHideGraceTimer"
        interval: 120
        repeat: false
        onTriggered: {
            root.phase = root.pendingHidePhase
            root.message = root.pendingHideMessage
            capsule.opacity = 0
            root.visible = false
        }
    }

    Connections {
        target: tooltipController
        function onCapsuleChanged(visibility, newPhase, msg, hasPosition, moveX, moveY) {
            if (visibility) {
                // Bridge brief IDLE snapshots between processing phases so the
                // same window stays mapped instead of disappearing and reopening.
                capsuleHideGraceTimer.stop()
                root.phase = newPhase
                root.message = msg
                if (hasPosition) {
                    root.targetX = moveX
                    root.targetY = moveY
                    root.updatePosition()
                }
                capsule.opacity = 1
                if (!root.visible) root.visible = true
            } else {
                root.pendingHidePhase = newPhase
                root.pendingHideMessage = msg
                capsuleHideGraceTimer.restart()
            }
        }
    }

    // ---------------- capsule body ----------------
    Rectangle {
        id: capsule
        objectName: "capsuleFrame"
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.top: parent.top
        anchors.topMargin: 4

        readonly property int kHeight: 42
        readonly property int kFrameWidth: 149
        readonly property int kPillWidth: 141
        readonly property int kButtonSize: 24
        readonly property int kGap: 4
        readonly property int kRadius: 18

        width: kFrameWidth
        height: kHeight
        color: "transparent"
        clip: false

        // The visible pill is 141x36 inside the 149x42 Sketch frame.
        // Use a local frosted layer instead of window-level blur: the latter
        // also affects the transparent positioning padding and creates an
        // unwanted outer outline around the capsule.
        Rectangle {
            id: capsuleFrostedLayer
            objectName: "capsuleFrostedLayer"
            x: 4
            y: root.isStatus ? 3 : 2
            width: capsule.kPillWidth
            height: 36
            radius: 18
            color: D.DTK.themeType === D.ApplicationHelper.DarkType
                   ? Qt.rgba(0.14, 0.15, 0.16, 0.94)
                   : Qt.rgba(0.961, 0.961, 0.961, 0.94)
        }

        Rectangle {
            id: capsuleSurface
            objectName: "capsuleSurface"
            x: 4
            y: root.isStatus ? 3 : 2
            width: capsule.kPillWidth
            height: 36
            radius: 18
            color: "transparent"
            border.width: 1
            border.color: root.isProgressState ? "transparent"
                          : D.DTK.themeType === D.ApplicationHelper.DarkType
                            ? "#26ffffff" : "#0a000000"
        }

        // A conical gradient fills only the capsule border ring. Rotating the
        // gradient creates the Sketch light effect without moving a dashed gap.
        Shape {
            id: polishGlow
            objectName: "polishGlow"
            x: capsuleSurface.x
            y: capsuleSurface.y
            width: capsuleSurface.width
            height: capsuleSurface.height
            antialiasing: true
            layer.enabled: true
            layer.samples: 4
            visible: root.isProgressState
            property real glowAngle: 0

            ShapePath {
                objectName: "polishGlowPath"
                fillRule: ShapePath.OddEvenFill
                strokeColor: "transparent"
                strokeWidth: 0
                fillColor: "white"

                PathMove { x: 18; y: 0 }
                PathLine { x: 123; y: 0 }
                PathArc { x: 141; y: 18; radiusX: 18; radiusY: 18; direction: PathArc.Clockwise }
                PathArc { x: 123; y: 36; radiusX: 18; radiusY: 18; direction: PathArc.Clockwise }
                PathLine { x: 18; y: 36 }
                PathArc { x: 0; y: 18; radiusX: 18; radiusY: 18; direction: PathArc.Clockwise }
                PathArc { x: 18; y: 0; radiusX: 18; radiusY: 18; direction: PathArc.Clockwise }

                PathMove { x: 18; y: 2 }
                PathLine { x: 123; y: 2 }
                PathArc { x: 139; y: 18; radiusX: 16; radiusY: 16; direction: PathArc.Clockwise }
                PathArc { x: 123; y: 34; radiusX: 16; radiusY: 16; direction: PathArc.Clockwise }
                PathLine { x: 18; y: 34 }
                PathArc { x: 2; y: 18; radiusX: 16; radiusY: 16; direction: PathArc.Clockwise }
                PathArc { x: 18; y: 2; radiusX: 16; radiusY: 16; direction: PathArc.Clockwise }

                fillGradient: ConicalGradient {
                    objectName: "polishGlowGradient"
                    centerX: polishGlow.width / 2
                    centerY: polishGlow.height / 2
                    angle: polishGlow.glowAngle
                    GradientStop { position: 0.00; color: Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.10) }
                    GradientStop { position: 0.16; color: Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.95) }
                    GradientStop { position: 0.28; color: "#b9ecff" }
                    GradientStop { position: 0.42; color: Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.16) }
                    GradientStop { position: 0.72; color: Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.10) }
                    GradientStop { position: 0.88; color: Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.72) }
                    GradientStop { position: 1.00; color: Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.10) }
                }
            }

            NumberAnimation on glowAngle {
                from: 0
                to: 360
                duration: 2400
                loops: Animation.Infinite
                running: root.isProgressState
            }
        }

        // ---- idle: start-recording microphone button ----
        Item {
            id: microphoneButton
            objectName: "microphoneButton"
            width: capsule.kButtonSize
            height: capsule.kButtonSize
            anchors {
                left: parent.left
                leftMargin: 10
                verticalCenter: parent.verticalCenter
            }
            visible: !root.isStatus
            Accessible.name: qsTr("Start recording")
            Accessible.role: Accessible.Button
            Accessible.onPressAction: tooltipController.requestToggle()

            Rectangle {
                anchors.fill: parent
                radius: width / 2
                color: "transparent"
            }

            D.DciIcon {
                anchors.centerIn: parent
                width: 16
                height: 16
                sourceSize: Qt.size(width, height)
                theme: D.DTK.themeType
                name: "voice_input"
                palette.foreground: "#0058DE"
            }

            // The Sketch microphone has three sound-reactive forms: outline
            // while silent, a small pickup mark while speaking, and a filled
            // capsule for loud input. Keep the DCI base and overlay only the
            // details that differ between those symbols.
            Rectangle {
                objectName: "microphoneSpeakingMark"
                // Normal speech fills only the lower part of the mic; keep
                // the upper capsule hollow. The DCI glyph is inset in the hit target.
                x: 10
                y: 9
                width: 4
                height: 4
                radius: 2
                color: root.accent
                opacity: 0.8
                visible: root.recording && tooltipController.microphoneState === "speaking"
            }
            Rectangle {
                objectName: "microphoneLoudFill"
                x: 10
                y: 5
                width: 4
                height: 8
                radius: 2
                color: root.accent
                visible: root.recording && tooltipController.microphoneState === "loud"
            }

            MouseArea {
                id: microphoneArea
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: tooltipController.requestToggle()
            }
        }

        // ---- idle/recording waveform ----
        AudioWaveform {
            id: waveArea
            objectName: "capsuleWaveform"
            anchors {
                left: microphoneButton.right
                leftMargin: capsule.kGap
                verticalCenter: parent.verticalCenter
            }
            width: implicitWidth
            height: implicitHeight
            visible: root.idle || root.recording
            active: root.recording
            dotMode: root.idle || (root.recording && tooltipController.audioLevel <= 0)
            animate: true
            levels: tooltipController.audioLevels
            color: root.accent
        }

        Label {
            id: recordingTimer
            anchors {
                left: waveArea.right
                leftMargin: 6
                verticalCenter: parent.verticalCenter
            }
            visible: !root.isStatus
            width: 30
            text: tooltipController.recordingDuration
            color: D.DTK.themeType === D.ApplicationHelper.DarkType ? "#f1f2f3" : "#333840"
            opacity: 1
            font.pixelSize: 12
            horizontalAlignment: Text.AlignHCenter
        }

        // ---- transcribing/cancelling: centered status ----
        Row {
            id: statusContent
            objectName: "capsuleStatus"
            anchors.centerIn: capsuleSurface
            spacing: 8
            visible: root.isStatus

            D.DciIcon {
                objectName: "capsuleStatusIcon"
                anchors.verticalCenter: parent.verticalCenter
                width: 16
                height: 16
                sourceSize: Qt.size(width, height)
                theme: D.DTK.themeType
                name: root.statusIcon.length > 0 ? root.statusIcon : "voice_input"
                property color statusTint: root.statusIcon.length > 0 ? "#ff4d3a"
                    : (D.DTK.themeType === D.ApplicationHelper.DarkType ? "#e3e5e8" : "#3d4148")
                palette.foreground: statusTint
                visible: root.statusIcon.length > 0
            }
            Label {
                objectName: "capsuleStatusMessage"
                width: root.statusIcon.length > 0 ? 92 : 117
                text: root.message
                elide: Text.ElideRight
                wrapMode: Text.NoWrap
                horizontalAlignment: root.statusIcon.length > 0 ? Text.AlignLeft : Text.AlignHCenter
                // Error/status icons carry the red emphasis from the design;
                // keep the accompanying label in the normal text color.
                color: D.DTK.themeType === D.ApplicationHelper.DarkType ? "#e3e5e8" : "#3d4148"
                font.pixelSize: 13
                verticalAlignment: Text.AlignVCenter
            }
        }

        MouseArea {
            anchors.fill: parent
            z: 10
            cursorShape: Qt.PointingHandCursor
            enabled: root.idle || root.recording
            onClicked: tooltipController.requestToggle()
        }
    }

}
