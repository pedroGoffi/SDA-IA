cmake_minimum_required(VERSION 3.25)

project(SDA
    VERSION 0.1.0
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
find_package(OpenCL REQUIRED)

file(GLOB_RECURSE SDA_SOURCES
    CONFIGURE_DEPENDS
    src/*.cpp
)

add_executable(
    sda
    ${SDA_SOURCES}
)

target_include_directories(sda
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
)

target_compile_options(sda
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

target_link_libraries(
    sda
    PRIVATE
        OpenCL::OpenCL
)