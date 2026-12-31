cmake_minimum_required(VERSION 3.20)
project(blazeface_native VERSION 3.0.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(blazeface_decode SHARED
    csrc/decode_and_nms.cc
)
target_include_directories(blazeface_decode PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(blazeface_decode PRIVATE
    -Wall -Wextra -Werror -O3
)

enable_testing()
add_executable(test_abi_c11 csrc/abi_check.c)
target_include_directories(test_abi_c11 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(test_abi_c11 PRIVATE -Wall -Wextra -Werror)
add_test(NAME abi_c11_parity COMMAND test_abi_c11)
