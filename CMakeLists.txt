# NAME: Mayura Zadane   DATE: 05/31/2026

cmake_minimum_required(VERSION 3.10)
project(Project2_ContentBasedImageRetrieval)

set(CMAKE_CXX_STANDARD 17)
set(OpenCV_DIR "C:/msys64/ucrt64/lib/cmake/opencv4")

find_package(OpenCV REQUIRED)

include_directories(${OpenCV_INCLUDE_DIRS} include)

set(SHARED_SRC
    src/csv_util.cpp
    src/features.cpp
)

add_executable(cbir src/cbir.cpp ${SHARED_SRC})
target_link_libraries(cbir ${OpenCV_LIBS})

add_executable(compute_features src/compute_features.cpp ${SHARED_SRC})
target_link_libraries(compute_features ${OpenCV_LIBS})

add_executable(cbir_query src/cbir_query.cpp ${SHARED_SRC})
target_link_libraries(cbir_query ${OpenCV_LIBS})