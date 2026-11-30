/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 TM4C123 Tiny MLP Track Circuit Demo contributors
 *
 * Minimal Cortex-M4 / TM4C123 interrupt interface.
 *
 * This header intentionally contains only what this project needs from the
 * large TI/Luminary device header:
 *   - the IRQn_Type values required by core_cm4.h
 *   - the NVIC priority-bit count
 *   - the exception handler prototypes used by startup_tm4c.c
 *
 * It does NOT contain TI peripheral register definitions.  The rest of the
 * project uses TivaWare headers (hw_memmap.h, gpio.h, ssi.h, ...) directly.
 */

#ifndef TM4C_IRQ_H
#define TM4C_IRQ_H

/* Cortex-M4 core configuration, matching TM4C123GH6PM. */
#define __CM4_REV                 0x0102U
#define __MPU_PRESENT             1U
#define __NVIC_PRIO_BITS          3U
#define __Vendor_SysTickConfig    0U
#define __FPU_PRESENT             1U
#define TARGET_IS_BLIZZARD_RA1    1

/*
 * IRQ numbers used by this project.  Values are the architectural
 * Cortex-M4 exception numbers and the TM4C123 UART0 interrupt number.
 */
typedef enum {
    NonMaskableInt_IRQn = -14,
    HardFault_IRQn      = -13,
    MemoryManagement_IRQn = -12,
    BusFault_IRQn       = -11,
    UsageFault_IRQn     = -10,
    SVCall_IRQn         = -5,
    DebugMonitor_IRQn   = -4,
    PendSV_IRQn         = -2,
    SysTick_IRQn        = -1,
    UART0_IRQn          = 5
} IRQn_Type;

/* CMSIS core definitions (NVIC, SysTick, SCB, ...). */
#include "core_cm4.h"

/* Exception handlers referenced by the vector table in startup_tm4c.c. */
void NMI_Handler(void);
void HardFault_Handler(void);
void MemManage_Handler(void);
void BusFault_Handler(void);
void UsageFault_Handler(void);
void SVC_Handler(void);
void DebugMon_Handler(void);
void PendSV_Handler(void);
void SysTick_Handler(void);

/* Assertion hook implemented by bsp.c. */
extern void assert_failed(char const *file, int line);

#endif /* TM4C_IRQ_H */