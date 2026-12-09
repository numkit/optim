cmake_minimum_required(VERSION 3.20)
project(numkit_optim VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(NUMKIT_OPTIM_BUILD_TESTS "Build numkit_optim C++ unit tests" ON)

include(FetchContent)

if(NOT TARGET numkit_value)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../value/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../value" _deps/numkit_value)
    else()
        FetchContent_Declare(
            numkit_value
            GIT_REPOSITORY https://github.com/numkit/value.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_value)
    endif()
endif()

if(NOT TARGET numkit_sys)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../sys/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../sys" _deps/numkit_sys)
    else()
        FetchContent_Declare(
            numkit_sys
            GIT_REPOSITORY https://github.com/numkit/sys.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_sys)
    endif()
endif()

if(NOT TARGET stem::optim)
    find_package(stem_optim QUIET CONFIG)
    if(TARGET stem::stem_optim AND NOT TARGET stem::optim)
        add_library(stem::optim ALIAS stem::stem_optim)
    endif()
endif()
if(NOT TARGET stem::optim)
    set(STEM_OPTIM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/optim/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_OPTIM)
        set(FETCHCONTENT_SOURCE_DIR_STEM_OPTIM "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/optim" CACHE PATH "Local stem_optim checkout")
    endif()
    FetchContent_Declare(
        stem_optim
        GIT_REPOSITORY https://github.com/stemcpp/optim.git
        GIT_TAG        1b22a0a78136a0116ab2fea239aada970cd8d010
    )
    FetchContent_MakeAvailable(stem_optim)
endif()

add_library(numkit_optim STATIC
    src/options.cpp
    src/fzero.cpp
    src/fminbnd.cpp
    src/fminsearch.cpp
    src/embedded_fzero_a.cpp
    src/embedded_fzero_b.cpp
    src/embedded_fminsearch.cpp
    src/embedded_fminunc.cpp
    src/embedded_fsolve.cpp
    src/embedded_lsqnonlin.cpp
    src/embedded_quadprog.cpp
    src/embedded_linprog.cpp
    src/embedded_fmincon_a.cpp
    src/embedded_fmincon_b.cpp
    src/module.cpp
)
add_library(numkit::optim ALIAS numkit_optim)

target_compile_definitions(numkit_optim PUBLIC NUMKIT_OPTIM_STATIC=1)

target_include_directories(numkit_optim
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_optim
    PUBLIC  numkit_value stem::optim
    PRIVATE numkit_sys
)

if(MSVC)
    target_compile_options(numkit_optim PRIVATE /W4 /MP /bigobj)
else()
    target_compile_options(numkit_optim PRIVATE -Wall -Wextra -fPIC)
endif()

if(NUMKIT_OPTIM_BUILD_TESTS AND NUMKIT_BUILD_TESTS)
    enable_testing()
    if(NOT TARGET GTest::gtest_main)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()

    add_executable(numkit_optim_test tests/cpp_api_test.cpp)
    target_link_libraries(numkit_optim_test PRIVATE numkit_optim numkit_sys GTest::gtest_main)
    if(MSVC)
        target_compile_options(numkit_optim_test PRIVATE /W4 /MP /bigobj)
    endif()
    add_test(NAME numkit_optim_test COMMAND numkit_optim_test)
endif()
