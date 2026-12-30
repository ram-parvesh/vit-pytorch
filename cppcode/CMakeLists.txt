cmake_minimum_required(VERSION 3.18)
project(cifar10_vit LANGUAGES CXX CUDA)

find_package(Torch REQUIRED)

add_executable(cifar10_vit
    main.cpp
    vit.cpp
    normalize.cu
)
target_compile_features(cifar10_vit PRIVATE cxx_std_17)
target_link_libraries(cifar10_vit PRIVATE ${TORCH_LIBRARIES})
target_compile_definitions(cifar10_vit PRIVATE CIFAR10_PROJECT_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}\")
set_property(TARGET cifar10_vit PROPERTY CUDA_STANDARD 14)
set_property(TARGET cifar10_vit PROPERTY CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
