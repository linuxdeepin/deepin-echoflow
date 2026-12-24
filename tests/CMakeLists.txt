# SPDX-FileCopyrightText: 2026 Hualet Wang
# SPDX-License-Identifier: GPL-3.0-or-later

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.16)
    project(deepin-echoflow-focused-tests LANGUAGES CXX)

    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_AUTOMOC ON)

    find_package(Qt6 REQUIRED COMPONENTS Core DBus Gui Network Test Widgets Qml Quick)
    find_package(Dtk6 COMPONENTS Widget Gui Declarative REQUIRED)
    enable_testing()

    add_executable(test_logging_rules test_logging_rules.cpp)
    target_include_directories(test_logging_rules PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
    target_link_libraries(test_logging_rules PRIVATE Qt6::Core Qt6::Test)
    add_test(NAME test_logging_rules COMMAND test_logging_rules)
    add_executable(test_feature_state test_feature_state.cpp)
    target_include_directories(test_feature_state PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src)
    target_link_libraries(test_feature_state PRIVATE Qt6::Core Qt6::Test)
    add_test(NAME test_feature_state COMMAND test_feature_state)

    add_executable(test_onboarding_state
        test_onboarding_state.cpp
        ../src/ui-host/OnboardingState.cpp)
    target_include_directories(test_onboarding_state PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
    target_link_libraries(test_onboarding_state PRIVATE Qt6::Core Qt6::Test)
    add_test(NAME test_onboarding_state COMMAND test_onboarding_state)

    add_executable(test_ui_dbus_adaptor
        test_ui_dbus_adaptor.cpp
        ../src/ui-host/UiDbusAdaptor.cpp)
    target_include_directories(test_ui_dbus_adaptor PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
    target_link_libraries(test_ui_dbus_adaptor PRIVATE Qt6::Core Qt6::DBus Qt6::Test)
    add_test(NAME test_ui_dbus_adaptor COMMAND test_ui_dbus_adaptor)

    add_executable(test_ui_activation_server
        test_ui_activation_server.cpp
        ../src/ui-host/UiActivationServer.cpp)
    target_include_directories(test_ui_activation_server PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
    target_link_libraries(test_ui_activation_server PRIVATE
        Qt6::Core Qt6::Network Qt6::Test)
    add_test(NAME test_ui_activation_server COMMAND test_ui_activation_server)

    add_executable(test_ui_activation_host
        test_ui_activation_host.cpp
        ../src/ui-host/UiActivationHost.cpp
        ../src/ui-host/UiActivationServer.cpp)
    target_include_directories(test_ui_activation_host PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
    target_link_libraries(test_ui_activation_host PRIVATE
        Qt6::Core Qt6::Network Qt6::Test)
    add_test(NAME test_ui_activation_host COMMAND test_ui_activation_host)

    add_executable(test_onboarding_setup_controller
        test_onboarding_setup_controller.cpp
        ../src/ui-host/ModelSetupAdapter.cpp
        ../src/ui-host/ModelDownloadCoordinator.cpp
        ../src/ui-host/ModelDownloader.cpp
        ../src/ui-host/OnboardingSetupController.cpp
        ../src/ui-host/SetupCommandRunner.cpp
        ../src/ui-host/OnboardingState.cpp)
    target_include_directories(test_onboarding_setup_controller PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/service)
    target_link_libraries(test_onboarding_setup_controller PRIVATE
        Qt6::Core Qt6::Network Qt6::Test)
    add_test(NAME test_onboarding_setup_controller
        COMMAND test_onboarding_setup_controller)

    add_executable(test_onboarding_dialog
        test_onboarding_dialog.cpp
        ../src/ui-host/onboarding.qrc
        ../src/ui-host/OnboardingDialog.cpp
        ../src/ui-host/OnboardingSetupController.cpp
        ../src/ui-host/SetupCommandRunner.cpp
        ../src/ui-host/OnboardingState.cpp)
    set_property(TARGET test_onboarding_dialog PROPERTY AUTORCC ON)
    target_include_directories(test_onboarding_dialog PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
    target_link_libraries(test_onboarding_dialog PRIVATE
        Qt6::Core Qt6::Test Qt6::Widgets Qt6::Qml Qt6::Quick
    Dtk6::Widget Dtk6::Gui Dtk6::Declarative)
    add_test(NAME test_onboarding_dialog COMMAND test_onboarding_dialog)
    set_tests_properties(test_onboarding_dialog PROPERTIES
        ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

    find_package(Qt6 REQUIRED COMPONENTS Qml Quick)
    set(capsule_test_platform offscreen)
    if(Qt6_VERSION VERSION_GREATER_EQUAL 6.8)
        string(APPEND capsule_test_platform ":configfile=${CMAKE_CURRENT_SOURCE_DIR}/capsule-test-screens.json")
    endif()
    add_executable(test_capsule_controller
        test_capsule_controller.cpp
        ../src/ui-host/icons.qrc
        ../src/ui-host/CapsuleController.cpp
        ../src/ui-host/SmartPolishPromptController.cpp
        ../src/ui-host/ScreenGeometry.cpp)
    set_property(TARGET test_capsule_controller PROPERTY AUTORCC ON)
    target_include_directories(test_capsule_controller PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
    target_link_libraries(test_capsule_controller PRIVATE
        Qt6::Core Qt6::Gui Qt6::Qml Qt6::Quick Qt6::Test Dtk6::Gui Dtk6::Core)
    add_test(NAME test_capsule_controller COMMAND test_capsule_controller)
    set_tests_properties(test_capsule_controller PROPERTIES
        ENVIRONMENT "QT_QPA_PLATFORM=${capsule_test_platform};QT_QUICK_BACKEND=software")
    add_executable(test_long_press_detector
        test_long_press_detector.cpp
        ../src/ui-host/LongPressDetector.cpp)
    target_include_directories(test_long_press_detector PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
    target_link_libraries(test_long_press_detector PRIVATE Qt6::Core Qt6::Test)
    add_test(NAME test_long_press_detector COMMAND test_long_press_detector)
    return()
endif()

find_package(Qt6 REQUIRED COMPONENTS Gui Network Test Widgets)
find_package(Dtk6 COMPONENTS Widget Gui Declarative REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
qt_standard_project_setup()

function(echoflow_enable_dead_strip target)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_link_options(${target} PRIVATE "LINKER:--gc-sections")
    endif()
endfunction()

add_test(NAME session_lifecycle_tests
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_session_lifecycle.py)

add_test(NAME compare_denoise_tests
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_compare_denoise.py)

add_executable(test_logging_rules test_logging_rules.cpp)
target_include_directories(test_logging_rules PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
target_link_libraries(test_logging_rules PRIVATE Qt6::Core Qt6::Test)
echoflow_enable_dead_strip(test_logging_rules)
add_test(NAME test_logging_rules COMMAND test_logging_rules)

add_executable(test_feature_state test_feature_state.cpp)
target_include_directories(test_feature_state PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_feature_state PRIVATE Qt6::Core Qt6::Test)
echoflow_enable_dead_strip(test_feature_state)
add_test(NAME test_feature_state COMMAND test_feature_state)

add_executable(test_dock_plugin
    test_dock_plugin.cpp
    ../src/dock-plugin/echoflowdockplugin.cpp
    ../src/ui-host/UiDbusAdaptor.cpp
    ../src/ui-host/DockItemVisibility.cpp
    ../src/dock-plugin/DockPluginRegistration.cpp)
target_include_directories(test_dock_plugin PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src ${DDE_DOCK_INCLUDE_DIRS})
target_link_libraries(test_dock_plugin PRIVATE
    Qt6::Core Qt6::DBus Qt6::Gui Qt6::Widgets Qt6::Test)
echoflow_enable_dead_strip(test_dock_plugin)
add_test(NAME test_dock_plugin COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/run_dbus_test.py $<TARGET_FILE:test_dock_plugin>)
set_tests_properties(test_dock_plugin PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

set(ECHOFLOW_TESTS
    test_addon_command_client
    test_audio_segmenter
    test_audio_level_meter
    test_config
    test_crispasr_engine
    test_qwen_stream
    test_encoder_cache
    test_voice_session
    test_committer
    test_selftest
    test_model_catalog
    test_recorder_command
    test_segment_asr_worker
    test_silero_live_segmenter
    test_live_segmenter_factory
    test_live_stream_transcriber
    test_live_audio_queue
    test_live_stream_endpoint
    test_ui_notifier
    test_text_joiner
    test_polish_prompt
    test_streaming_denoiser
    test_streaming_text_polisher
    test_vad_metrics
    test_vad_backend
    test_single_instance
    test_benchmark_manifest
    test_transcription_quality)

foreach(test_target ${ECHOFLOW_TESTS})
    add_executable(${test_target} ${test_target}.cpp)
    target_link_libraries(${test_target} PRIVATE echoflow_service Qt6::Test pthread)
    echoflow_enable_dead_strip(${test_target})
    add_test(NAME ${test_target} COMMAND ${test_target})
endforeach()

target_sources(test_ui_notifier PRIVATE
    ../src/ui-host/UiSocketServer.cpp
    ../src/ui-host/CapsuleController.cpp
    ../src/ui-host/ScreenGeometry.cpp)
target_include_directories(test_ui_notifier PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
target_link_libraries(test_ui_notifier PRIVATE Qt6::Gui)
set_tests_properties(test_ui_notifier PROPERTIES
    TIMEOUT 15 ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

find_package(Fcitx5Core REQUIRED)
add_executable(test_voice_preedit test_voice_preedit.cpp)
target_link_libraries(test_voice_preedit PRIVATE Qt6::Test Fcitx5::Core)
add_test(NAME test_voice_preedit COMMAND test_voice_preedit)

add_executable(test_onboarding_state
    test_onboarding_state.cpp
    ../src/ui-host/OnboardingState.cpp)
target_include_directories(test_onboarding_state PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
target_link_libraries(test_onboarding_state PRIVATE Qt6::Core Qt6::Test)
echoflow_enable_dead_strip(test_onboarding_state)
add_test(NAME test_onboarding_state COMMAND test_onboarding_state)

add_executable(test_ui_dbus_adaptor
    test_ui_dbus_adaptor.cpp
    ../src/ui-host/UiDbusAdaptor.cpp)
target_include_directories(test_ui_dbus_adaptor PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
target_link_libraries(test_ui_dbus_adaptor PRIVATE Qt6::Core Qt6::DBus Qt6::Test)
echoflow_enable_dead_strip(test_ui_dbus_adaptor)
add_test(NAME test_ui_dbus_adaptor COMMAND test_ui_dbus_adaptor)

add_executable(test_ui_activation_server
    test_ui_activation_server.cpp
    ../src/ui-host/UiActivationServer.cpp)
target_include_directories(test_ui_activation_server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
target_link_libraries(test_ui_activation_server PRIVATE
    Qt6::Core Qt6::Network Qt6::Test)
echoflow_enable_dead_strip(test_ui_activation_server)
add_test(NAME test_ui_activation_server COMMAND test_ui_activation_server)

add_executable(test_ui_activation_host
    test_ui_activation_host.cpp
    ../src/ui-host/UiActivationHost.cpp
    ../src/ui-host/UiActivationServer.cpp)
target_include_directories(test_ui_activation_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
target_link_libraries(test_ui_activation_host PRIVATE
    Qt6::Core Qt6::Network Qt6::Test)
echoflow_enable_dead_strip(test_ui_activation_host)
add_test(NAME test_ui_activation_host COMMAND test_ui_activation_host)

add_executable(test_onboarding_setup_controller
    test_onboarding_setup_controller.cpp
    ../src/ui-host/ModelSetupAdapter.cpp
    ../src/ui-host/ModelDownloadCoordinator.cpp
    ../src/ui-host/ModelDownloader.cpp
    ../src/ui-host/OnboardingSetupController.cpp
    ../src/ui-host/SetupCommandRunner.cpp
    ../src/ui-host/OnboardingState.cpp)
target_include_directories(test_onboarding_setup_controller PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/service)
target_link_libraries(test_onboarding_setup_controller PRIVATE
    Qt6::Core Qt6::Network Qt6::Test)
echoflow_enable_dead_strip(test_onboarding_setup_controller)
add_test(NAME test_onboarding_setup_controller
    COMMAND test_onboarding_setup_controller)

add_executable(test_onboarding_dialog
    test_onboarding_dialog.cpp
    ../src/ui-host/icons.qrc
    ../src/ui-host/onboarding.qrc
    ../src/ui-host/qml.qrc
    ../src/ui-host/OnboardingDialog.cpp
    ../src/ui-host/OnboardingSetupController.cpp
    ../src/ui-host/SetupCommandRunner.cpp
    ../src/ui-host/OnboardingState.cpp)
set_property(TARGET test_onboarding_dialog PROPERTY AUTORCC ON)
target_include_directories(test_onboarding_dialog PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
target_link_libraries(test_onboarding_dialog PRIVATE
    Qt6::Core Qt6::Test Qt6::Widgets Qt6::Qml Qt6::Quick
    Dtk6::Widget Dtk6::Gui Dtk6::Declarative)
echoflow_enable_dead_strip(test_onboarding_dialog)
add_test(NAME test_onboarding_dialog COMMAND test_onboarding_dialog)
set_tests_properties(test_onboarding_dialog PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")

find_package(Qt6 REQUIRED COMPONENTS Qml Quick)
set(capsule_test_platform offscreen)
if(Qt6_VERSION VERSION_GREATER_EQUAL 6.8)
    string(APPEND capsule_test_platform ":configfile=${CMAKE_CURRENT_SOURCE_DIR}/capsule-test-screens.json")
endif()
add_executable(test_capsule_controller
    test_capsule_controller.cpp
    ../src/ui-host/icons.qrc
    ../src/ui-host/CapsuleController.cpp
    ../src/ui-host/SmartPolishPromptController.cpp
    ../src/ui-host/ScreenGeometry.cpp)
set_property(TARGET test_capsule_controller PROPERTY AUTORCC ON)
target_include_directories(test_capsule_controller PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
target_link_libraries(test_capsule_controller PRIVATE
    Qt6::Core Qt6::Gui Qt6::Qml Qt6::Quick Qt6::Test Dtk6::Gui Dtk6::Core)
echoflow_enable_dead_strip(test_capsule_controller)
add_test(NAME test_capsule_controller COMMAND test_capsule_controller)
set_tests_properties(test_capsule_controller PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=${capsule_test_platform};QT_QUICK_BACKEND=software")

add_executable(test_long_press_detector
    test_long_press_detector.cpp
    ../src/ui-host/LongPressDetector.cpp)
target_include_directories(test_long_press_detector PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
target_link_libraries(test_long_press_detector PRIVATE Qt6::Core Qt6::Test)
echoflow_enable_dead_strip(test_long_press_detector)
add_test(NAME test_long_press_detector COMMAND test_long_press_detector)

target_include_directories(test_benchmark_manifest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks)
target_sources(test_benchmark_manifest PRIVATE benchmarks/BenchmarkManifest.cpp)

add_test(NAME spec_tests
    COMMAND bash ${CMAKE_SOURCE_DIR}/tests/spec/run_spec.sh
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_test(NAME performance_gate_tests
    COMMAND ${Python3_EXECUTABLE} -m unittest -v tests.test_performance_gate
        tests.test_release_evidence tests.test_release_performance_driver)
set_tests_properties(performance_gate_tests PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(test_server_shutdown test_server_shutdown.cpp
    ../src/ui-host/ModelUninstallGuard.cpp)
target_include_directories(test_server_shutdown PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host)
target_link_libraries(test_server_shutdown PRIVATE echoflow_service Qt6::Core Qt6::Test)
echoflow_enable_dead_strip(test_server_shutdown)
add_test(NAME test_server_shutdown COMMAND test_server_shutdown)
set_tests_properties(test_server_shutdown PROPERTIES TIMEOUT 10)

add_executable(voice_latency_benchmark benchmarks/voice_latency_benchmark.cpp)
target_link_libraries(voice_latency_benchmark PRIVATE echoflow_service pthread)
echoflow_enable_dead_strip(voice_latency_benchmark)

add_executable(vad_replay_benchmark benchmarks/vad_replay_benchmark.cpp)
target_sources(vad_replay_benchmark PRIVATE benchmarks/BenchmarkManifest.cpp)
target_include_directories(vad_replay_benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks)
target_link_libraries(vad_replay_benchmark PRIVATE echoflow_service Qt6::Core pthread)
echoflow_enable_dead_strip(vad_replay_benchmark)

add_executable(stream_profile_benchmark benchmarks/stream_profile_benchmark.cpp)
target_link_libraries(stream_profile_benchmark PRIVATE echoflow_service Qt6::Core pthread)
echoflow_enable_dead_strip(stream_profile_benchmark)

add_executable(transcription_quality_benchmark benchmarks/transcription_quality_benchmark.cpp)
target_link_libraries(transcription_quality_benchmark PRIVATE echoflow_service Qt6::Core pthread)
echoflow_enable_dead_strip(transcription_quality_benchmark)

add_executable(live_replay_benchmark benchmarks/live_replay_benchmark.cpp)
target_link_libraries(live_replay_benchmark PRIVATE echoflow_service Qt6::Core pthread)
echoflow_enable_dead_strip(live_replay_benchmark)

add_executable(test_model_uninstall
    test_model_uninstall.cpp
    ../src/ui-host/EchoFlowSettings.cpp
    ../src/ui-host/ModelRowWidget.cpp
    ../src/ui-host/ModelUninstallGuard.cpp
    ../src/service/ModelUseLock.cpp
    ../src/ui-host/SettingsDialog.cpp
    ../src/ui-host/SettingsViewModel.cpp
    ../src/ui-host/ShortcutCaptureGuard.cpp
    ../src/ui-host/SystemShortcutLookup.cpp
    ../src/ui-host/ModelDownloadCoordinator.cpp
    ../src/ui-host/ModelDownloader.cpp
    ../src/ui-host/settings.qrc
    ../src/ui-host/icons.qrc
    ../src/ui-host/qml.qrc)
set_property(TARGET test_model_uninstall PROPERTY AUTORCC ON)
target_include_directories(test_model_uninstall PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/service)
target_compile_definitions(test_model_uninstall PRIVATE ECHOFLOW_TESTING)
target_link_libraries(test_model_uninstall PRIVATE
    Qt6::Test Qt6::Widgets Qt6::Quick Qt6::Qml Qt6::Network Qt6::DBus
    Dtk6::Core Dtk6::Widget Dtk6::Gui Dtk6::Declarative)
add_test(NAME test_model_uninstall COMMAND test_model_uninstall)
set_tests_properties(test_model_uninstall PROPERTIES
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen;QT_QUICK_BACKEND=software" TIMEOUT 30)

if(TARGET Fcitx5::Utils)
    add_executable(test_shortcut_keys test_shortcut_keys.cpp)
    target_include_directories(test_shortcut_keys PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/fcitx-addon
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/service)
    target_link_libraries(test_shortcut_keys PRIVATE Qt6::Test Fcitx5::Utils)
    add_test(NAME test_shortcut_keys COMMAND test_shortcut_keys)
endif()

add_executable(test_system_shortcuts test_system_shortcuts.cpp ../src/ui-host/SystemShortcutLookup.cpp)
target_include_directories(test_system_shortcuts PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/ui-host ${CMAKE_CURRENT_SOURCE_DIR}/../src/service)
target_link_libraries(test_system_shortcuts PRIVATE Qt6::Core Qt6::Test Qt6::DBus)
add_test(NAME test_system_shortcuts COMMAND test_system_shortcuts)
set_tests_properties(test_system_shortcuts PROPERTIES TIMEOUT 15)
