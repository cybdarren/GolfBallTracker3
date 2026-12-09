cmake_minimum_required(VERSION 3.16)
project(golf_ball_tracker CXX)

# C++20 is required: libcamera >= 0.1 headers use std::span.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")

# --- OpenCV ---
find_package(OpenCV REQUIRED)

# --- libcamera (via pkg-config) ---
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBCAMERA REQUIRED libcamera)

# --- HailoRT ---
# The hailort_*.deb installs libhailort.so and headers under /usr.
# Prefer its CMake package if present, else locate the lib/headers directly.
find_package(HailoRT CONFIG QUIET)
if(NOT HailoRT_FOUND)
    find_path(HAILORT_INCLUDE_DIR hailo/hailort.hpp
              PATHS /usr/include /usr/local/include)
    find_library(HAILORT_LIBRARY NAMES hailort
                 PATHS /usr/lib /usr/lib/aarch64-linux-gnu /usr/local/lib)
    if(NOT HAILORT_INCLUDE_DIR OR NOT HAILORT_LIBRARY)
        message(FATAL_ERROR
            "HailoRT not found. Install hailort_5.5.0_arm64.deb first "
            "(provides libhailort + headers).")
    endif()
endif()

add_executable(golf_ball_tracker
    src/main.cpp
    src/config.cpp
    src/camera.cpp
    src/hailo_infer.cpp
    src/tracker.cpp
    src/drawer.cpp
    src/display_output.cpp
    src/stream_output.cpp
)

target_include_directories(golf_ball_tracker PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${LIBCAMERA_INCLUDE_DIRS}
)

target_link_libraries(golf_ball_tracker PRIVATE
    ${OpenCV_LIBS}
    ${LIBCAMERA_LIBRARIES}
)

if(HailoRT_FOUND)
    target_link_libraries(golf_ball_tracker PRIVATE HailoRT::libhailort)
else()
    target_include_directories(golf_ball_tracker PRIVATE ${HAILORT_INCLUDE_DIR})
    target_link_libraries(golf_ball_tracker PRIVATE ${HAILORT_LIBRARY})
endif()

# libcamera headers need the include dir on the compiler command line.
target_compile_options(golf_ball_tracker PRIVATE ${LIBCAMERA_CFLAGS_OTHER})
