// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later

import QtQuick 2.15

Item {
    id: root
    property var levels: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    property bool active: false
    property bool animate: true
    property bool dotMode: false
    property color color: "#0081ff"
    readonly property int barCount: 10
    readonly property int barWidth: 2
    readonly property real barSpacing: 4
    // The ten 2px columns at 6px pitch occupy 56px; the Sketch
    // symbol frame reserves one trailing pixel for its 57px layout width.
    implicitWidth: barCount * (barWidth + barSpacing) - barSpacing + 1
    implicitHeight: 18

    Repeater {
        model: root.barCount
        Rectangle {
            id: bar
            required property int index
            objectName: "audioBar" + index
            readonly property real level: {
                if (root.levels.length === 0) return 0
                // Legacy senders may provide fewer bands; current service sends one
                // independent value per displayed bar.
                var position = index * (root.levels.length - 1) / (root.barCount - 1)
                var left = Math.floor(position)
                var right = Math.min(left + 1, root.levels.length - 1)
                var fraction = position - left
                return Math.max(0, Math.min(1,
                    root.levels[left] * (1 - fraction) + root.levels[right] * fraction))
            }
            x: index * (root.barWidth + root.barSpacing)
            anchors.verticalCenter: parent.verticalCenter
            width: root.barWidth
            // The capture side already applies one shared gain. Keep the
            // current frame's relative amplitudes when converting to pixels.
            property real displayedLevel: 0
            property bool ready: false
            height: root.dotMode ? root.barWidth : root.barWidth + (root.height - root.barWidth) * displayedLevel
            radius: width / 2
            color: root.color

            function updateLevel() {
                if (!ready) return
                levelAnimation.stop()
                if (!root.active || !root.visible) {
                    displayedLevel = 0
                } else if (!root.animate) {
                    displayedLevel = level
                } else {
                    levelAnimation.from = displayedLevel
                    levelAnimation.to = level
                    levelAnimation.duration = level > displayedLevel ? 40 : 150
                    levelAnimation.start()
                }
            }
            onLevelChanged: updateLevel()
            Component.onCompleted: {
                ready = true
                updateLevel()
            }
            Connections {
                target: root
                function onActiveChanged() { bar.updateLevel() }
                function onVisibleChanged() { bar.updateLevel() }
                function onAnimateChanged() { bar.updateLevel() }
            }
            NumberAnimation {
                id: levelAnimation
                target: bar
                property: "displayedLevel"
            }
        }
    }
}
