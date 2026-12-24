# SPDX-FileCopyrightText: 2026 Hualet Wang
# SPDX-License-Identifier: GPL-3.0-or-later

find_package(PkgConfig REQUIRED)
pkg_check_modules(DDE_DOCK REQUIRED dde-dock)
find_package(Qt6 REQUIRED COMPONENTS Core DBus Gui Widgets)
find_package(Dtk6 REQUIRED COMPONENTS Core)

set(CMAKE_AUTOMOC ON)
add_library(deepin-echoflow-dock MODULE
    echoflowdockplugin.h
    echoflowdockplugin.cpp
    deepin-echoflow-dock.json)
target_include_directories(deepin-echoflow-dock PRIVATE
    ${DDE_DOCK_INCLUDE_DIRS}
    ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(deepin-echoflow-dock PRIVATE
    Qt6::Core Qt6::DBus Qt6::Gui Qt6::Widgets)
set_target_properties(deepin-echoflow-dock PROPERTIES PREFIX "lib")
option(ECHOFLOW_INSTALL_DOCK_PLUGIN "Install EchoFlow into the DDE tray-loader group" ON)
set(ECHOFLOW_DOCK_PLUGIN_INSTALL_DIR "/usr/lib/dde-dock/plugins" CACHE PATH
    "Plugin directory scanned by dde-tray-loader")
if(ECHOFLOW_INSTALL_DOCK_PLUGIN)
    add_executable(deepin-echoflow-dock-registration
        dock-registration-main.cpp
        DockPluginRegistration.cpp
        DockPluginRegistration.h)
    target_link_libraries(deepin-echoflow-dock-registration PRIVATE Qt6::Core Dtk6::Core)
    install(TARGETS deepin-echoflow-dock-registration RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    install(TARGETS deepin-echoflow-dock
        LIBRARY DESTINATION "${ECHOFLOW_DOCK_PLUGIN_INSTALL_DIR}")
    install(FILES "${CMAKE_SOURCE_DIR}/src/ui-host/icons/deepin-echoflow.svg"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/dde-dock/icons/dcc-setting")
endif()
