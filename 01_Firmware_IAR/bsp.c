/*
 * 板级支持包（BSP）
 *
 * 主要提供：
 *   1. assert_failed：断言失败时复位；
 *   2. SysTick_Handler：一个简单的 LED 翻转示例。
 *
 * 注意：当前主程序没有启动 SysTick，所以这个中断不会执行。
 * 如果以后启用 SysTick，需要确认它不会和主程序的三色灯控制冲突。
 */
#include "tm4c_cmsis.h"
#include <stdint.h>
#include <stdbool.h>
#include "hw_types.h"
#include "hw_memmap.h"
#include "sysctl.h"
#include "gpio.h"
#include "systick.h"

#define RED_LED   GPIO_PIN_1   /* PF1 红色 LED */
#define BLUE_LED  GPIO_PIN_2   /* PF2 蓝色 LED */
#define GREEN_LED GPIO_PIN_3   /* PF3 绿色 LED */

/* 当前被 SysTick 示例选中的 LED，默认绿色。 */
volatile uint8_t current_led = GREEN_LED;

/* 断言失败：直接复位系统，避免带错误继续运行。 */
__stackless void assert_failed(char const *file, int line)
{
    NVIC_SystemReset();
}

/*
 * SysTick 中断示例：翻转 current_led 对应的 LED。
 * 当前工程没有调用 SysTick 配置函数，因此不会自动运行。
 */
void SysTick_Handler(void)
{
    unsigned char value;

    value = GPIOPinRead(GPIO_PORTF_BASE, current_led);
    GPIOPinWrite(GPIO_PORTF_BASE, current_led, ~value);
}