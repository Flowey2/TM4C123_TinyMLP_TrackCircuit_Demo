/*
 * TM4C123GH6PM 启动文件（IAR 语法）
 *
 * 作用：
 *   1. 定义中断向量表 .intvec；
 *   2. 提供默认异常处理函数；
 *   3. 把 UART0 中断挂到 IRQ5，供 main.c 的 UART 接收使用。
 *
 * 注意：
 *   - 向量表必须覆盖实际使用的外设 IRQ；
 *   - 未使用的中断统一指向 Unused_Handler，触发后会复位；
 *   - SysTick_Handler 在 bsp.c 中有强定义，这里只是弱别名。
 */
#include "tm4c_cmsis.h"

extern int CSTACK$$Limit;
void __iar_program_start(void);
void Unused_Handler(void);
void UART0_IRQHandler(void);

/* 中断向量表：前 16 项是内核异常，后面是外设 IRQ。 */
int const __vector_table[] @ ".intvec" =
{
    (int)&CSTACK$$Limit,       /* 初始栈顶 */
    (int)&__iar_program_start, /* 复位入口 */
    (int)&NMI_Handler,
    (int)&HardFault_Handler,
    (int)&MemManage_Handler,
    (int)&BusFault_Handler,
    (int)&UsageFault_Handler,
    0,  /* 保留 */
    0,  /* 保留 */
    0,  /* 保留 */
    0,  /* 保留 */
    (int)&SVC_Handler,
    (int)&DebugMon_Handler,
    0,  /* 保留 */
    (int)&PendSV_Handler,
    (int)&SysTick_Handler,

    /* 外设中断 IRQ0..IRQ15；当前只使用 UART0（IRQ5） */
    (int)&Unused_Handler,      /* IRQ0  GPIO Port A */
    (int)&Unused_Handler,      /* IRQ1  GPIO Port B */
    (int)&Unused_Handler,      /* IRQ2  GPIO Port C */
    (int)&Unused_Handler,      /* IRQ3  GPIO Port D */
    (int)&Unused_Handler,      /* IRQ4  GPIO Port E */
    (int)&UART0_IRQHandler,    /* IRQ5  UART0，接收 Python 数据 */
    (int)&Unused_Handler,      /* IRQ6  UART1 */
    (int)&Unused_Handler,      /* IRQ7  SSI0 */
    (int)&Unused_Handler,      /* IRQ8  I2C0 */
    (int)&Unused_Handler,      /* IRQ9  PWM Fault */
    (int)&Unused_Handler,      /* IRQ10 PWM Generator 0 */
    (int)&Unused_Handler,      /* IRQ11 PWM Generator 1 */
    (int)&Unused_Handler,      /* IRQ12 PWM Generator 2 */
    (int)&Unused_Handler,      /* IRQ13 Quadrature Encoder 0 */
    (int)&Unused_Handler,      /* IRQ14 ADC Sequence 0 */
    (int)&Unused_Handler       /* IRQ15 ADC Sequence 1 */
};

/* 硬件错误：复位，避免带错误继续运行。 */
__stackless void HardFault_Handler(void) {
    assert_failed("HardFault", __LINE__);
}

/* 不可屏蔽中断：复位。 */
__stackless void NMI_Handler(void) {
    assert_failed("NMI", __LINE__);
}

/* 内存管理错误：复位。 */
__stackless void MemManage_Handler(void) {
    assert_failed("MemManage", __LINE__);
}

/* 总线错误：复位。 */
__stackless void BusFault_Handler(void) {
    assert_failed("BusFault", __LINE__);
}

/* 用法错误：复位。 */
__stackless void UsageFault_Handler(void) {
    assert_failed("UsageFault", __LINE__);
}

/* 未使用中断的默认处理：复位。 */
__stackless void Unused_Handler(void) {
    assert_failed("Unused", __LINE__);
}

/* 没有被强定义覆盖时，这些异常走默认处理。 */
#pragma weak SVC_Handler       = Unused_Handler
#pragma weak DebugMon_Handler  = Unused_Handler
#pragma weak PendSV_Handler    = Unused_Handler
#pragma weak SysTick_Handler   = Unused_Handler