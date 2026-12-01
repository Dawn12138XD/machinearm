set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR cortex-m7)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

# 优先查找 STM32Cube 扩展包或系统的 arm-none-eabi-gcc
find_program(ARM_GCC arm-none-eabi-gcc
    HINTS 
    "C:/Users/FREE/AppData/Local/stm32cube/bundles/gnu-tools-for-stm32/14.3.1+st.2/bin"
    "$ENV{LOCALAPPDATA}/stm32cube/bundles/gnu-tools-for-stm32/14.3.1+st.2/bin"
)

if(ARM_GCC)
    get_filename_component(ARM_GCC_DIR "${ARM_GCC}" DIRECTORY)
    set(CMAKE_C_COMPILER "${ARM_GCC_DIR}/arm-none-eabi-gcc.exe")
    set(CMAKE_ASM_COMPILER "${ARM_GCC_DIR}/arm-none-eabi-gcc.exe")
    set(CMAKE_SIZE "${ARM_GCC_DIR}/arm-none-eabi-size.exe")
    set(CMAKE_OBJCOPY "${ARM_GCC_DIR}/arm-none-eabi-objcopy.exe")
    set(CMAKE_OBJDUMP "${ARM_GCC_DIR}/arm-none-eabi-objdump.exe")
else()
    set(CMAKE_C_COMPILER arm-none-eabi-gcc)
    set(CMAKE_ASM_COMPILER arm-none-eabi-gcc)
    set(CMAKE_SIZE arm-none-eabi-size)
    set(CMAKE_OBJCOPY arm-none-eabi-objcopy)
    set(CMAKE_OBJDUMP arm-none-eabi-objdump)
endif()

set(CMAKE_EXECUTABLE_SUFFIX ".elf")
