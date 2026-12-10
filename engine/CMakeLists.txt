cmake_minimum_required(VERSION 3.16)
project(volengine CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(volcore src/backtest.cpp src/orderbook.cpp src/market.cpp)
target_include_directories(volcore PUBLIC src)
target_compile_options(volcore PRIVATE -Wall -Wextra)

add_executable(volengine src/main.cpp)
target_link_libraries(volengine volcore)

enable_testing()
add_executable(engine_tests tests/test_engine.cpp)
target_link_libraries(engine_tests volcore)
add_test(NAME engine_tests COMMAND engine_tests)
