// SPDX-FileCopyrightText: 2026 Hualet Wang
// SPDX-License-Identifier: GPL-3.0-or-later
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.deepin.dtk 1.0 as D
import org.deepin.dtk.style 1.0 as DS

Item {
    id: root
    objectName: "onboardingRoot"
    width: 800
    height: 600
    property int page: 0
    property string pendingShortcutId: "right_alt"
    property bool shortcutConflict: false
    property bool voiceTestActive: false
    property bool testAltHeld: false
    property bool testCtrlHeld: false
    readonly property color accent: D.DTK.palette.highlight
    readonly property color ink: "#252d3a"
    readonly property color muted: "#68717d"

    Connections {
        target: onboardingView
        function onHoldShortcutChanged() {
            if (root.page !== 2) root.pendingShortcutId = onboardingView.holdShortcutId
        }
    }
    Connections {
        target: setupController
        function onViewStateChanged() {
            if (root.page === 3 && setupController.complete)
                Qt.callLater(root.activateTryInput)
        }
    }
    onPageChanged: {
        if (page === 1) Qt.callLater(root.ensureDownloadedModelSelection)
        if (page === 3) Qt.callLater(function() { wzTestArea.forceActiveFocus() })
        else stopVoiceTestIfActive()
    }

    function activateTryInput() {
        if (root.page !== 3 || !setupController.complete || setupController.running) return
        onboardingView.requestActivate()
        wzTestArea.forceActiveFocus()
        Qt.inputMethod.update(Qt.ImQueryAll)
    }
    function startVoiceTestIfNeeded() {
        let matched = false
        if (pendingShortcutId === "right_alt") matched = testAltHeld
        else if (pendingShortcutId === "right_ctrl") matched = testCtrlHeld
        else matched = testAltHeld && testCtrlHeld
        if (matched && !voiceTestActive) {
            voiceTestActive = true
            onboardingView.startVoiceTest()
        }
    }
    function stopVoiceTestIfActive() {
        if (voiceTestActive) {
            voiceTestActive = false
            onboardingView.stopVoiceTest()
        }
        testAltHeld = false
        testCtrlHeld = false
    }

    function hasModel() {
        return setupController.models.some(function(model) { return model.downloaded })
    }
    function hasSelectedDownloadedModel() {
        return setupController.models.some(function(model) {
            return model.downloaded && model.selected
        })
    }
    function ensureDownloadedModelSelection() {
        const models = setupController.models
        if (models.some(function(model) { return model.downloaded && model.selected })) return
        const firstDownloaded = models.find(function(model) { return model.downloaded })
        if (firstDownloaded) selectModel(firstDownloaded.id)
    }
    function nextPage() {
        if (page === 1 && !hasSelectedDownloadedModel()) return
        if (page === 2) {
            if (pendingShortcutId === onboardingView.handsFreeShortcutId) {
                shortcutConflict = true
                return
            }
            shortcutConflict = false
            onboardingView.selectShortcut(pendingShortcutId)
            page = 3
            // Complete installation and Fcitx setup before entering the
            // dedicated try-it page; page four is only for testing input.
            if (!setupController.complete && !setupController.running)
                setupController.start()
            return
        }
        if (page < 3) {
            page += 1
        } else if (setupController.running) {
            return
        } else if (setupController.failed) {
            setupController.retryFailed()
        } else if (setupController.complete) {
            stopVoiceTestIfActive()
            onboardingView.close()
        } else {
            setupController.start()
        }
    }
    function previousPage() { page = Math.max(0, page - 1) }
    function showLaterDialog() { laterDialog.show() }
    function selectModel(modelId) {
        if (setupController.setSelectedModelId(modelId))
            onboardingView.modelSelectionChanged(modelId)
    }
    function startModelDownload(modelId) {
        return setupController.beginModelDownload(modelId)
    }
    function selectShortcut(shortcutId) {
        if (pendingShortcutId !== shortcutId) stopVoiceTestIfActive()
        pendingShortcutId = shortcutId
        shortcutConflict = false
    }

    Component.onCompleted: pendingShortcutId = onboardingView.holdShortcutId

    Image {
        objectName: "onboardingBackground"
        anchors.fill: parent
        source: "qrc:/onboarding/design-step-" + (root.page + 1) + ".png"
        fillMode: Image.PreserveAspectFit
        smooth: true
        cache: true
    }

    MouseArea {
        objectName: "windowDragArea"
        x: 0; y: 0; width: parent.width - 160; height: 40
        acceptedButtons: Qt.LeftButton
        property point pressOffset
        onPressed: pressOffset = Qt.point(mouse.x, mouse.y)
        onPositionChanged: if (pressed) {
            onboardingView.x += mouse.x - pressOffset.x
            onboardingView.y += mouse.y - pressOffset.y
        }
    }
    RowLayout {
        id: windowControls
        objectName: "windowControls"
        anchors.top: parent.top
        anchors.right: parent.right
        width: 80
        height: 40
        spacing: 0

        D.WindowButton {
            objectName: "minimizeButton"
            Layout.preferredWidth: 40
            Layout.minimumWidth: 40
            Layout.maximumWidth: 40
            Layout.preferredHeight: 40
            Layout.fillWidth: true
            Layout.fillHeight: true
            hoverEnabled: true
            icon.name: "window_minimize"
            Accessible.name: qsTr("Minimize")
            onClicked: onboardingView.showMinimized()
        }
        D.WindowButton {
            objectName: "closeButton"
            Layout.preferredWidth: 40
            Layout.minimumWidth: 40
            Layout.maximumWidth: 40
            Layout.preferredHeight: 40
            Layout.fillWidth: true
            Layout.fillHeight: true
            hoverEnabled: true
            icon.name: "window_close"
            Accessible.name: qsTr("Close")
            onClicked: onboardingView.close()
        }
    }

    // Left-side copy is positioned in the text-safe area of the supplied art.
    Item {
        id: pageContent
        x: 40
        y: 145
        width: 392
        height: 370

        Column {
            id: introCopy
            visible: root.page === 0
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.topMargin: 69
            spacing: 0
            Row {
                objectName: "introHeading"
                property string titleText: qsTr("Voice input, instant text")
                width: parent.width
                height: 49
                spacing: 0
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: qsTr("Voice input,")
                    font.pixelSize: D.DTK.fontManager.t2.pixelSize
                    font.weight: Font.Medium
                    color: root.ink
                }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    objectName: "introAccentWord"
                    text: qsTr("instant text")
                    font.pixelSize: D.DTK.fontManager.t2.pixelSize
                    font.weight: Font.Medium
                    color: root.accent
                }
            }
            Item { width: 1; height: 20 }
            Text {
                objectName: "introDescriptionLabel"
                text: qsTr("Speak and see your words appear in real time")
                font: D.DTK.fontManager.t6
                color: root.muted
                wrapMode: Text.WordWrap
                width: parent.width
                height: 18
            }
        }

        Item {
            id: modelCopy
            visible: root.page === 1
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.topMargin: 5
            height: 300
            Row {
                anchors.left: parent.left
                anchors.top: parent.top
                objectName: "modelHeading"
                width: parent.width
                height: 49
                spacing: 0
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: qsTr("First use:")
                    font.pixelSize: D.DTK.fontManager.t2.pixelSize
                    font.weight: Font.Medium
                    color: root.ink
                }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    objectName: "modelHeadingAccent"
                    text: qsTr("download a local model")
                    font.pixelSize: D.DTK.fontManager.t2.pixelSize
                    font.weight: Font.Medium
                    color: root.accent
                }
            }
            Text {
                id: modelDescription
                objectName: "modelDescription"
                anchors.left: parent.left
                anchors.top: parent.top
                anchors.topMargin: 55
                width: parent.width
                height: 18
                text: qsTr("Afterwards, no network is needed")
                font: D.DTK.fontManager.t6
                color: root.muted
            }
            Column {
                id: modelCards
                objectName: "modelCards"
                anchors.left: parent.left
                anchors.top: modelDescription.bottom
                anchors.topMargin: 20
                width: parent.width
                spacing: 10
                Repeater {
                model: setupController.models
                delegate: Rectangle {
                    id: modelCard
                    objectName: "modelCard_" + modelData.id
                    required property int index
                    required property var modelData
                    width: modelCopy.width
                    height: 50
                    radius: 7
                    color: Qt.rgba(1, 1, 1, 0.84)
                    readonly property bool selectedDownloaded: modelData.downloaded && modelData.selected
                    // Local progress values updated by modelProgressChanged
                    // so the Repeater is not rebuilt on every byte update.
                    property int localDone: modelData.done
                    property int localTotal: modelData.total
    Canvas {
        objectName: "modelRowBottomShadow_" + modelCard.modelData.id
        anchors.fill: modelCard
        visible: true
        z: 0.5
        property color shadowColor: Qt.rgba(0, 0, 0, 0.05)
        property real shadowHeight: 1
        onPaint: {
            const ctx = getContext("2d")
            ctx.clearRect(0, 0, width, height)
            ctx.fillStyle = shadowColor
            ctx.beginPath()
            ctx.moveTo(0, height / 2)
            ctx.lineTo(0, height - modelCard.radius)
            ctx.quadraticCurveTo(0, height, modelCard.radius, height)
            ctx.lineTo(width - modelCard.radius, height)
            ctx.quadraticCurveTo(width, height, width, height - modelCard.radius)
            ctx.lineTo(width, height / 2)
            ctx.closePath()
            ctx.fill()
            ctx.globalCompositeOperation = "destination-out"
            ctx.fillStyle = "black"
            ctx.beginPath()
            ctx.moveTo(0, height / 2 - shadowHeight)
            ctx.lineTo(0, height - modelCard.radius - shadowHeight)
            ctx.quadraticCurveTo(0, height - shadowHeight, modelCard.radius, height - shadowHeight)
            ctx.lineTo(width - modelCard.radius, height - shadowHeight)
            ctx.quadraticCurveTo(width, height - shadowHeight, width, height - modelCard.radius - shadowHeight)
            ctx.lineTo(width, height / 2 - shadowHeight)
            ctx.closePath()
            ctx.fill()
            ctx.globalCompositeOperation = "source-over"
        }
        Component.onCompleted: requestPaint()
    }
                    Connections {
                        target: setupController
                        function onModelProgressChanged(modelId, done, total) {
                            if (modelId === modelCard.modelData.id) {
                                modelCard.localDone = done
                                modelCard.localTotal = total
                            }
                        }
                    }
                    MouseArea {
                        anchors.fill: parent
                        z: 0
                        enabled: modelCard.modelData.downloaded && !modelCard.selectedDownloaded
                        cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                        onClicked: root.selectModel(modelCard.modelData.id)
                    }
                    Item {
                        anchors.fill: parent
                        z: 1
                        RadioButton {
                            id: modelSelectionRadio
                            objectName: "modelSelectionRadio_" + modelCard.modelData.id
                            x: 14
                            anchors.verticalCenter: parent.verticalCenter
                            anchors.verticalCenterOffset: -2
                            width: 20
                            height: 20
                            padding: 0
                            text: ""
                            checked: modelCard.selectedDownloaded
                            enabled: modelCard.modelData.downloaded
                            onClicked: {
                                if (!modelCard.selectedDownloaded)
                                    root.selectModel(modelCard.modelData.id)
                            }
                        }
                        Column {
                            anchors.left: parent.left
                            anchors.leftMargin: 44
                            anchors.right: modelTrailing.left
                            anchors.rightMargin: 8
                            anchors.verticalCenter: parent.verticalCenter
                            spacing: 1
                            Text {
                                id: modelNameLabel
                                text: modelCard.modelData.name
                                font: D.DTK.fontManager.t6
                                color: root.ink
                                elide: Text.ElideRight
                                width: parent.width
                                ToolTip.visible: truncated && modelNameHover.containsMouse
                                ToolTip.text: text
                                ToolTip.delay: 500
                                MouseArea {
                                    id: modelNameHover
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    acceptedButtons: Qt.NoButton
                                }
                            }
                            Text {
                                id: modelDescriptionLabel
                                visible: !modelCard.modelData.downloading
                                text: modelCard.modelData.error.length > 0 ? modelCard.modelData.error : modelCard.modelData.description
                                font: D.DTK.fontManager.t10
                                color: modelCard.modelData.error.length > 0 ? "#dc7777" : "#9aa0a8"
                                elide: Text.ElideRight
                                width: parent.width
                                ToolTip.visible: truncated && modelDescriptionHover.containsMouse
                                ToolTip.text: text
                                ToolTip.delay: 500
                                MouseArea {
                                    id: modelDescriptionHover
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    acceptedButtons: Qt.NoButton
                                }
                            }
                            RowLayout {
                                objectName: "modelDownloadProgressRow_" + modelCard.modelData.id
                                visible: modelCard.modelData.downloading
                                width: parent.width
                                spacing: 6
                                D.ProgressBar {
                                    id: modelDownloadProgress
                                    objectName: "modelProgressBar_" + modelCard.modelData.id
                                    Layout.preferredWidth: 130
                                    Layout.minimumWidth: 70
                                    Layout.maximumWidth: 270
                                    Layout.fillWidth: true
                                    implicitHeight: 10
                                    value: modelCard.localTotal > 0
                                           ? modelCard.localDone / modelCard.localTotal : 0
                                    indeterminate: modelCard.localTotal <= 0
                                }
                                D.Label {
                                    id: downloadProgressLabel
                                    objectName: "modelProgressStatus_" + modelCard.modelData.id
                                    text: modelCard.localTotal > 0
                                          ? (modelCard.localDone / 1048576).toFixed(1)
                                            + " MB / "
                                            + (modelCard.localTotal / 1048576).toFixed(1) + " MB"
                                          : (modelCard.localDone / 1048576).toFixed(1) + " MB"
                                    color: "#9aa0a8"
                                    font: D.DTK.fontManager.t10
                                    elide: Text.ElideRight
                                    Layout.preferredWidth: 105
                                    Layout.minimumWidth: 90
                                    Layout.maximumWidth: 105
                                    Layout.fillWidth: true
                                    ToolTip.visible: truncated && progressStatusHover.containsMouse
                                    ToolTip.text: text
                                    ToolTip.delay: 500
                                    MouseArea {
                                        id: progressStatusHover
                                        anchors.fill: parent
                                        hoverEnabled: true
                                        acceptedButtons: Qt.NoButton
                                    }
                                }
                            }
                        }
                        D.Button {
                            id: modelTrailing
                            objectName: "modelTrailing_" + modelCard.modelData.id
                            anchors.right: parent.right
                            anchors.rightMargin: 10
                            anchors.verticalCenter: parent.verticalCenter
                            width: modelCard.modelData.downloading ? 68
                                   : modelCard.modelData.downloaded ? 0 : 50
                            height: 30
                            visible: modelCard.modelData.downloading || !modelCard.modelData.downloaded
                            text: modelCard.modelData.downloading
                                  ? qsTr("Cancel download")
                                  : modelCard.modelData.error.length > 0 ? qsTr("Retry download") : qsTr("Download")
                            font: D.DTK.fontManager.t8
                            hoverEnabled: true
                            readonly property color actionTextColor: modelCard.modelData.downloading
                                ? "#505761" : root.accent
                            palette.buttonText: actionTextColor
                            contentItem: D.Label {
                                objectName: "modelTrailingLabel_" + modelCard.modelData.id
                                text: modelTrailing.text
                                font: modelTrailing.font
                                color: modelTrailing.actionTextColor
                                horizontalAlignment: Text.AlignHCenter
                                verticalAlignment: Text.AlignVCenter
                                elide: Text.ElideRight
                            }
                            enabled: modelCard.modelData.downloading
                                     || (!setupController.started && !setupController.running
                                         && setupController.modelState !== 1)
                            onClicked: {
                                if (modelCard.modelData.downloading)
                                    setupController.cancelModelDownload(modelCard.modelData.id)
                                else
                                    root.startModelDownload(modelCard.modelData.id)
                            }
                        }
                    }
                }
            }
            }
        }

        Column {
            id: shortcutCopy
            visible: root.page === 2
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.topMargin: 5
            spacing: 0
            Row {
                objectName: "shortcutHeading"
                width: parent.width
                height: 49
                spacing: 0
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: qsTr("Choose")
                    font.pixelSize: D.DTK.fontManager.t2.pixelSize
                    font.weight: Font.Medium
                    color: root.ink
                }
                Text {
                    objectName: "shortcutHeadingAccent"
                    anchors.verticalCenter: parent.verticalCenter
                    text: qsTr("shortcut")
                    font.pixelSize: D.DTK.fontManager.t2.pixelSize
                    font.weight: Font.Medium
                    color: root.accent
                }
            }
            Item { width: 1; height: 6 }
            Text {
                width: parent.width
                height: 18
                objectName: "shortcutDescriptionLabel"
                text: qsTr("Press the shortcut to start, release to finish")
                wrapMode: Text.WordWrap
                font: D.DTK.fontManager.t6
                color: root.muted
            }
            Item { width: 1; height: 20 }
            Item {
                objectName: "shortcutSelectorCard"
                width: parent.width
                height: 50

                Rectangle {
                    id: shortcutSelectorSurface
                    anchors.fill: parent
                    radius: 7
                    color: Qt.rgba(1, 1, 1, 0.84)
                }
                Canvas {
                    objectName: "shortcutSelectorBottomShadow"
                    anchors.fill: shortcutSelectorSurface
                    z: 0.5
                    // The onboarding artwork and model cards use the fixed light surface.
                    property color shadowColor: Qt.rgba(0, 0, 0, 0.05)
                    property real shadowHeight: 1
                    onPaint: {
                        const ctx = getContext("2d")
                        ctx.clearRect(0, 0, width, height)
                        ctx.fillStyle = shadowColor
                        ctx.beginPath()
                        ctx.moveTo(0, height / 2)
                        ctx.lineTo(0, height - shortcutSelectorSurface.radius)
                        ctx.quadraticCurveTo(0, height, shortcutSelectorSurface.radius, height)
                        ctx.lineTo(width - shortcutSelectorSurface.radius, height)
                        ctx.quadraticCurveTo(width, height, width, height - shortcutSelectorSurface.radius)
                        ctx.lineTo(width, height / 2)
                        ctx.closePath()
                        ctx.fill()
                        ctx.globalCompositeOperation = "destination-out"
                        ctx.fillStyle = "black"
                        ctx.beginPath()
                        ctx.moveTo(0, height / 2 - shadowHeight)
                        ctx.lineTo(0, height - shortcutSelectorSurface.radius - shadowHeight)
                        ctx.quadraticCurveTo(0, height - shadowHeight,
                                             shortcutSelectorSurface.radius, height - shadowHeight)
                        ctx.lineTo(width - shortcutSelectorSurface.radius, height - shadowHeight)
                        ctx.quadraticCurveTo(width, height - shadowHeight, width,
                                             height - shortcutSelectorSurface.radius - shadowHeight)
                        ctx.lineTo(width, height / 2 - shadowHeight)
                        ctx.closePath()
                        ctx.fill()
                        ctx.globalCompositeOperation = "source-over"
                    }
                    Component.onCompleted: requestPaint()
                }

                Column {
                    z: 1
                    anchors.left: parent.left
                    anchors.leftMargin: 14
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 1
                    Text {
                        text: qsTr("Hold mode")
                        font: D.DTK.fontManager.t6
                        color: root.ink
                    }
                    Text {
                        text: qsTr("Hold to talk, release to finish")
                        font: D.DTK.fontManager.t8
                        color: root.muted
                    }
                }
                D.ComboBox {
                    z: 1
                    id: shortcutSelector
                    objectName: "shortcutSelector"
                    anchors.right: parent.right
                    anchors.rightMargin: 8
                    anchors.verticalCenter: parent.verticalCenter
                    width: 142
                    height: 32
                    flat: true
                    font: D.DTK.fontManager.t8
                    model: [qsTr("Right Alt"), qsTr("Right Ctrl"), qsTr("Right Ctrl + Right Alt")]
                    currentIndex: root.pendingShortcutId === "right_ctrl" ? 1
                                 : root.pendingShortcutId === "right_ctrl_alt" ? 2 : 0
                    onActivated: function(index) {
                        const ids = ["right_alt", "right_ctrl", "right_ctrl_alt"]
                        root.selectShortcut(ids[index])
                    }
                }
            }
            Text {
                objectName: "shortcutConflict"
                visible: root.shortcutConflict
                text: qsTr("This shortcut is already used by hands-free mode")
                color: "#c43a43"
                font: D.DTK.fontManager.t8
            }
        }

        Item {
            id: tryCopy
            visible: root.page === 3
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.topMargin: 5
            Row {
                y: 0
                objectName: "tryHeading"
                width: parent.width
                height: 49
                spacing: 0
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: qsTr("Try")
                    font.pixelSize: D.DTK.fontManager.t2.pixelSize
                    font.weight: Font.Medium
                    color: root.ink
                }
                Text {
                    objectName: "tryHeadingAccent"
                    anchors.verticalCenter: parent.verticalCenter
                    text: qsTr("voice input")
                    font.pixelSize: D.DTK.fontManager.t2.pixelSize
                    font.weight: Font.Medium
                    color: root.accent
                }
            }
            Text {
                y: 47
                objectName: "tryDescriptionLabel"
                width: parent.width
                height: 18
                text: qsTr("Offline voice input, runs completely locally, protecting data privacy and security")
                wrapMode: Text.WordWrap
                font: D.DTK.fontManager.t6
                color: root.muted
            }
            TextArea {
                y: 79
                id: wzTestArea
                objectName: "wzTestArea"
                width: parent.width
                height: 142
                enabled: setupController.complete && !setupController.running
                placeholderText: qsTr("Hold %1 and try saying a sentence")
                                  .arg(shortcutName(root.pendingShortcutId))
                font.pixelSize: D.DTK.fontManager.t8.pixelSize
                font.weight: Font.Medium
                color: root.ink
                cursorDelegate: Rectangle {
                    id: tryInputCursor
                    width: 1
                    color: root.accent
                    property bool blinkOn: true
                    opacity: blinkOn ? 1 : 0
                    Timer {
                        interval: 500
                        repeat: true
                        running: wzTestArea.activeFocus && wzTestArea.enabled && root.page === 3
                        onTriggered: tryInputCursor.blinkOn = !tryInputCursor.blinkOn
                    }
                    Connections {
                        target: wzTestArea
                        function onCursorPositionChanged() {
                            tryInputCursor.blinkOn = true
                        }
                    }
                }
                cursorVisible: root.page === 3 && enabled
                wrapMode: TextEdit.Wrap
                leftPadding: 15
                rightPadding: 15
                topPadding: 13
                bottomPadding: 13
                selectByMouse: true
                focus: root.page === 3 && setupController.complete && !setupController.running
                TapHandler {
                    acceptedButtons: Qt.LeftButton
                    onTapped: root.activateTryInput()
                }
                Keys.onPressed: function(event) {
                    if (event.isAutoRepeat) return
                    if (event.key === Qt.Key_Alt) root.testAltHeld = true
                    if (event.key === Qt.Key_Control) root.testCtrlHeld = true
                    if (event.key === Qt.Key_Alt || event.key === Qt.Key_Control) {
                        root.startVoiceTestIfNeeded()
                        event.accepted = true
                    }
                }
                Keys.onReleased: function(event) {
                    if (event.key === Qt.Key_Alt) root.testAltHeld = false
                    if (event.key === Qt.Key_Control) root.testCtrlHeld = false
                    if (event.key === Qt.Key_Alt || event.key === Qt.Key_Control) {
                        root.stopVoiceTestIfActive()
                        event.accepted = true
                    }
                }
                onActiveFocusChanged: {
                    if (!activeFocus) root.stopVoiceTestIfActive()
                    else Qt.inputMethod.update(Qt.ImQueryAll)
                }
                background: Item {
                    Rectangle {
                        anchors.fill: parent
                        radius: 8
                        color: Qt.rgba(1, 1, 1, 0.86)
                    }
                    Canvas {
                        objectName: "voiceTestAreaBottomShadow"
                        anchors.fill: parent
                        z: 1
                        property color shadowColor: Qt.rgba(0, 0, 0, 0.05)
                        property real shadowHeight: 1
                        onPaint: {
                            const ctx = getContext("2d")
                            ctx.clearRect(0, 0, width, height)
                            ctx.fillStyle = shadowColor
                            ctx.beginPath()
                            ctx.moveTo(0, height / 2)
                            ctx.lineTo(0, height - 8)
                            ctx.quadraticCurveTo(0, height, 8, height)
                            ctx.lineTo(width - 8, height)
                            ctx.quadraticCurveTo(width, height, width, height - 8)
                            ctx.lineTo(width, height / 2)
                            ctx.closePath()
                            ctx.fill()
                            ctx.globalCompositeOperation = "destination-out"
                            ctx.fillStyle = "black"
                            ctx.beginPath()
                            ctx.moveTo(0, height / 2 - shadowHeight)
                            ctx.lineTo(0, height - 8 - shadowHeight)
                            ctx.quadraticCurveTo(0, height - shadowHeight, 8, height - shadowHeight)
                            ctx.lineTo(width - 8, height - shadowHeight)
                            ctx.quadraticCurveTo(width, height - shadowHeight, width, height - 8 - shadowHeight)
                            ctx.lineTo(width, height / 2 - shadowHeight)
                            ctx.closePath()
                            ctx.fill()
                            ctx.globalCompositeOperation = "source-over"
                        }
                        Component.onCompleted: requestPaint()
                        onShadowColorChanged: requestPaint()
                    }
                    Rectangle {
                        objectName: "voiceTestAreaBorder"
                        anchors.fill: parent
                        radius: 8
                        color: "transparent"
                        border.color: wzTestArea.activeFocus
                            ? Qt.rgba(root.accent.r, root.accent.g, root.accent.b, 0.6) : "#d8e0ea"
                        border.width: 1
                    }
                }
            }
            Text {
                y: 229
                objectName: "setupErrorLabel"
                visible: setupController.failed || setupController.error.length > 0
                width: parent.width
                text: setupController.modelError || setupController.serviceError
                      || setupController.fcitxError || setupController.error
                wrapMode: Text.WordWrap
                font: D.DTK.fontManager.t8
                color: "#c43a43"
            }
        }
    }

    D.DialogWindow {
        id: laterDialog
        objectName: "laterDialog"
        transientParent: onboardingView
        modality: Qt.WindowModal
        width: 416
        minimumWidth: 416
        maximumWidth: 416
        height: 164
        minimumHeight: 164
        maximumHeight: 164

        header: D.DialogTitleBar {
            Image {
                objectName: "laterDialogAppIcon"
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
            width: parent.width
            spacing: 8
            D.Label {
                objectName: "laterDialogMessage"
                Layout.fillWidth: true
                Layout.topMargin: 6
                horizontalAlignment: Text.AlignHCenter
                font: D.DTK.fontManager.t5
                text: qsTr("A model is required for speech input.")
                wrapMode: Text.WordWrap
            }
            Item { Layout.preferredHeight: 25 }
        }
        RowLayout {
            objectName: "laterDialogButtons"
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            // DialogWindow insets its content by 10px; offset that inset so
            // the visible button-to-window side gap is exactly 6px.
            anchors.leftMargin: 6 - DS.Style.dialogWindow.contentHMargin
            anchors.rightMargin: 6 - DS.Style.dialogWindow.contentHMargin
            anchors.bottomMargin: 6
            height: implicitHeight
            spacing: 6
            D.Button {
                objectName: "exitLaterButton"
                Layout.fillWidth: true
                Layout.preferredWidth: 1
                Layout.preferredHeight: 36
                text: qsTr("Exit")
                font: D.DTK.fontManager.t8
                onClicked: {
                    laterDialog.close()
                    onboardingView.dismissForLater()
                }
            }
            D.RecommandButton {
                objectName: "stayDownloadButton"
                Layout.fillWidth: true
                Layout.preferredWidth: 1
                Layout.preferredHeight: 36
                text: qsTr("Go to download")
                font: D.DTK.fontManager.t8
                onClicked: laterDialog.close()
            }
        }
    }

    Rectangle {
        id: footer
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        height: 70
        color: Qt.rgba(1, 1, 1, 0.88)

        Rectangle {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            height: 1
            color: Qt.rgba(0, 0, 0, 0.05)
        }
    }

    // Fixed to the Sketch 800x600 artboard coordinates to avoid layout
    // reflow differences between DTK controls and translated button labels.
    Row {
        id: pageIndicator
        objectName: "pageIndicator"
        x: 40
        y: 501
        height: 8
        spacing: 6
        Repeater {
            model: 4
            delegate: Rectangle {
                objectName: index === root.page ? "activePageIndicator" : "inactivePageIndicator_%1".arg(index)
                required property int index
                width: root.page === index ? 30 : 8
                height: 8
                radius: 4
                color: root.page === index ? root.accent : "#d8e0eb"
            }
        }
    }

    Text {
        objectName: "stepLabel"
        x: 20
        y: 558
        text: qsTr("Step %1/4").arg(root.page + 1)
        font: D.DTK.fontManager.t9
        color: "#7d8792"
    }

    Item {
        id: footerActions
        objectName: "footerActions"
        anchors.fill: parent

        D.Button {
            id: nextButtonControl
            objectName: "nextButton"
            anchors.right: parent.right
            anchors.rightMargin: 20
            y: 550
            width: root.page === 3
                   ? Math.min(240, Math.max(164, nextButtonControl.contentItem.implicitWidth + 32))
                   : 80
            height: 30
            hoverEnabled: true
            text: root.page < 3 ? qsTr("Next") : qsTr("Finish setup and start using")
            font: D.DTK.fontManager.t8
            contentItem: D.Label {
                objectName: "nextButtonLabel"
                text: nextButtonControl.text
                font: nextButtonControl.font
                color: root.accent
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                ToolTip.visible: nextButtonControl.hovered && truncated
                ToolTip.text: text
                ToolTip.delay: 500
                opacity: nextButtonControl.enabled ? 1.0 : 0.5
            }
            enabled: root.page === 1 ? root.hasSelectedDownloadedModel()
                : root.page < 3 ? true : !setupController.running
            onClicked: root.nextPage()
        }
        D.Button {
            id: backButtonControl
            objectName: "backButton"
            visible: root.page > 0
            anchors.right: nextButtonControl.left
            anchors.rightMargin: 10
            y: 550
            width: 80
            height: 30
            text: qsTr("Back")
            font: D.DTK.fontManager.t8
            onClicked: root.previousPage()
        }
        D.Button {
            id: modelLaterButtonControl
            objectName: "modelLaterButton"
            visible: root.page === 1 && !root.hasModel()
            anchors.right: backButtonControl.left
            anchors.rightMargin: 12
            y: 550
            width: Math.min(160, Math.max(48, modelLaterButtonControl.contentItem.implicitWidth + 12))
            height: 30
            text: qsTr("Download later")
            font: D.DTK.fontManager.t8
            flat: true
            padding: 0
            leftPadding: 0
            rightPadding: 0
            hoverEnabled: true
            background: Item { }
            contentItem: D.Label {
                objectName: "modelLaterButtonLabel"
                text: modelLaterButtonControl.text
                font: modelLaterButtonControl.font
                color: modelLaterButtonControl.hovered ? root.accent : root.ink
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                ToolTip.visible: modelLaterButtonControl.hovered && truncated
                ToolTip.text: text
                ToolTip.delay: 500
            }
            onClicked: laterDialog.show()
        }
    }

    function shortcutName(id) {
        if (id === "right_alt") return qsTr("Right Alt")
        if (id === "right_ctrl_alt") return qsTr("Right Ctrl + Right Alt")
        return qsTr("Right Ctrl")
    }

    function stateName(code) {
        switch (code) {
        case 1: return qsTr("In progress")
        case 2: return qsTr("Complete")
        case 3: return qsTr("Failed")
        default: return qsTr("Pending")
        }
    }
}
