#include <stdint.h>

#include "stm32h7xx.h"
#include "stm32h7xx_it.h"

extern uint32_t _estack;
extern uint32_t _sidata;
extern uint32_t _sdata;
extern uint32_t _edata;
extern uint32_t _sbss;
extern uint32_t _ebss;

int main(void);
void SystemInit(void);
void __libc_init_array(void);
void Reset_Handler(void);
void Default_Handler(void);

__attribute__((section(".isr_vector"), used, aligned(1024)))
const uintptr_t interrupt_vectors[16 + TIM24_IRQn + 1] = {
    [0 ... (16 + TIM24_IRQn)] = (uintptr_t)Default_Handler,
    [0] = (uintptr_t)&_estack,
    [1] = (uintptr_t)Reset_Handler,
    [2] = (uintptr_t)NMI_Handler,
    [3] = (uintptr_t)HardFault_Handler,
    [4] = (uintptr_t)MemManage_Handler,
    [5] = (uintptr_t)BusFault_Handler,
    [6] = (uintptr_t)UsageFault_Handler,
    [11] = (uintptr_t)SVC_Handler,
    [12] = (uintptr_t)DebugMon_Handler,
    [14] = (uintptr_t)PendSV_Handler,
    [15] = (uintptr_t)SysTick_Handler,
    [16 + FDCAN1_IT0_IRQn] = (uintptr_t)FDCAN1_IT0_IRQHandler,
    [16 + FDCAN1_IT1_IRQn] = (uintptr_t)FDCAN1_IT1_IRQHandler,
    [16 + FDCAN_CAL_IRQn] = (uintptr_t)FDCAN_CAL_IRQHandler,
    [16 + FDCAN2_IT0_IRQn] = (uintptr_t)FDCAN2_IT0_IRQHandler,
    [16 + FDCAN2_IT1_IRQn] = (uintptr_t)FDCAN2_IT1_IRQHandler,
    [16 + TIM3_IRQn] = (uintptr_t)TIM3_IRQHandler,
    [16 + TIM4_IRQn] = (uintptr_t)TIM4_IRQHandler,
    [16 + USART1_IRQn] = (uintptr_t)USART1_IRQHandler,
};

void Reset_Handler(void)
{
    uint32_t *source = &_sidata;
    uint32_t *destination;

    for (destination = &_sdata; destination < &_edata; ++destination) {
        *destination = *source++;
    }

    for (destination = &_sbss; destination < &_ebss; ++destination) {
        *destination = 0U;
    }

    SystemInit();
    __libc_init_array();
    (void)main();

    while (1) {
    }
}

void Default_Handler(void)
{
    while (1) {
    }
}
