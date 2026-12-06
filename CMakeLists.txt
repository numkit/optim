cmake_minimum_required(VERSION 3.20)
project(numkit_optim VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(FetchContent)

if(NOT TARGET numkit_ops)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../ops/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../ops" _deps/numkit_ops)
    else()
        FetchContent_Declare(
            numkit_ops
            GIT_REPOSITORY https://github.com/numkit/ops.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_ops)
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
        GIT_TAG        82a4e1288507594becc32f1dcd7554241053a7f3
    )
    FetchContent_MakeAvailable(stem_optim)
endif()

add_library(numkit_optim STATIC
    src/root_solve.cpp
    src/local/fzero.cpp
)
add_library(numkit::optim ALIAS numkit_optim)

target_include_directories(numkit_optim
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_optim PUBLIC numkit_value numkit_ops stem::optim)

if(MSVC)
    target_compile_options(numkit_optim PRIVATE /W4 /MP /bigobj)
else()
    target_compile_options(numkit_optim PRIVATE -Wall -Wextra -fPIC)
endif()
