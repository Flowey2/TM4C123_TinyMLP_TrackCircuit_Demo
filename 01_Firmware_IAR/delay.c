/*
 * 简单软件延时。
 * 参数 a 越大，循环次数越多，延时越长；具体时间与主频和优化等级有关。
 * 当前主程序主要用 SysCtlDelay，本函数只作为简单示例保留。
 */
#include "delay.h"

void delay(int volatile a)
{
    int volatile counter = 0;
    while (counter < a) {
        ++counter;
    }
}