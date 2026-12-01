cmake_minimum_required(VERSION 3.21)

project(dm_motor_h7 LANGUAGES C ASM)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

set(CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/Core")
set(DRIVER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/Drivers")
set(USER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/User")
set(HAL_DIR "${DRIVER_DIR}/STM32H7xx_HAL_Driver")
set(CMSIS_DIR "${DRIVER_DIR}/CMSIS")
set(LINKER_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/STM32H723VGTX_FLASH.ld")

set(FIRMWARE_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/main.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/clock.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/startup_stm32h723xx.c"
    "${CORE_DIR}/Src/fdcan.c"
    "${CORE_DIR}/Src/gpio.c"
    "${CORE_DIR}/Src/spi.c"
    "${CORE_DIR}/Src/usart.c"
    "${CORE_DIR}/Src/tim.c"
    "${CORE_DIR}/Src/stm32h7xx_hal_msp.c"
    "${CORE_DIR}/Src/stm32h7xx_it.c"
    "${CORE_DIR}/Src/system_stm32h7xx.c"
    "${CORE_DIR}/Src/syscalls.c"
    "${USER_DIR}/bsp_fdcan.c"
    "${USER_DIR}/arm_kin_dyn.c"
    "${USER_DIR}/arm_ctrl_alg.c"
    "${USER_DIR}/lcd_st7789.c"
    "${USER_DIR}/arm_lcd_ui.c"
    "${USER_DIR}/dm_motor_ctrl.c"
    "${USER_DIR}/dm_motor_drv.c"
    "${USER_DIR}/delay.c"
    "${HAL_DIR}/Src/stm32h7xx_hal.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_cortex.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_exti.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_fdcan.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_flash.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_flash_ex.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_gpio.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_hsem.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_pwr.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_pwr_ex.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_rcc.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_rcc_ex.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_dma.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_dma_ex.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_spi.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_spi_ex.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_tim.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_tim_ex.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_uart.c"
    "${HAL_DIR}/Src/stm32h7xx_hal_uart_ex.c"
)

foreach(source IN LISTS FIRMWARE_SOURCES)
    if(NOT EXISTS "${source}")
        message(FATAL_ERROR "源文件未找到: ${source}")
    endif()
endforeach()

if(NOT EXISTS "${LINKER_SCRIPT}")
    message(FATAL_ERROR "链接脚本未找到: ${LINKER_SCRIPT}")
endif()

add_executable(${PROJECT_NAME} ${FIRMWARE_SOURCES})

target_include_directories(${PROJECT_NAME} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CORE_DIR}/Inc"
    "${HAL_DIR}/Inc"
    "${HAL_DIR}/Inc/Legacy"
    "${CMSIS_DIR}/Device/ST/STM32H7xx/Include"
    "${CMSIS_DIR}/Include"
    "${USER_DIR}"
)

target_compile_definitions(${PROJECT_NAME} PRIVATE
    USE_HAL_DRIVER
    STM32H723xx
    HSE_VALUE=24000000UL
)

target_compile_options(${PROJECT_NAME} PRIVATE
    -mcpu=cortex-m7
    -mthumb
    -mfpu=fpv5-d16
    -mfloat-abi=hard
    -ffunction-sections
    -fdata-sections
    -fno-common
    -Wall
    -Wextra
    -Wno-unused-parameter
    $<$<COMPILE_LANGUAGE:C>:-Wno-override-init>
)

target_link_options(${PROJECT_NAME} PRIVATE
    -mcpu=cortex-m7
    -mthumb
    -mfpu=fpv5-d16
    -mfloat-abi=hard
    --specs=nano.specs
    --specs=nosys.specs
    "-T${LINKER_SCRIPT}"
    "-Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}.map"
    -Wl,--gc-sections
    -Wl,--print-memory-usage
)

target_link_libraries(${PROJECT_NAME} PRIVATE m)

set_target_properties(${PROJECT_NAME} PROPERTIES SUFFIX ".elf")

if(CMAKE_OBJCOPY)
    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_OBJCOPY} -O ihex $<TARGET_FILE:${PROJECT_NAME}> ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}.hex
        COMMAND ${CMAKE_OBJCOPY} -O binary $<TARGET_FILE:${PROJECT_NAME}> ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}.bin
        COMMAND ${CMAKE_SIZE} $<TARGET_FILE:${PROJECT_NAME}>
        COMMENT "生成 HEX、BIN 文件并输出内存占用"
    )
endif()
