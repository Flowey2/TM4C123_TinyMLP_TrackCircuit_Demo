/*
 * 项目：基于 Tiny MLP 的 ZPW-2000A 轨道电路七分类演示
 * 硬件：TM4C123GH6PM LaunchPad + DY-TIVA-PB V3.0 + 12864 UC1701 LCD
 *
 * 功能：
 *   1. 预存 6 组 600 维向量（正常/故障/降质），PF4 切换；
 *   2. 运行 600 -> 16(ReLU) -> 7 的 Tiny MLP；
 *   3. PF1 红 / PF2 蓝 / PF3 绿三色灯表示故障/不确定/正常；
 *   4. PC5/SPWM 输出 2.7 kHz PWM，经 74HC1G14 驱动蜂鸣器；
 *   5. UART0 接收 Python 发来的 DATA 帧，回 RX 结果；
 *   6. 支持 START / STOP / PING / BEEP 控制命令。
 *
 * 说明：
 *   - 模型权重、归一化、板级向量分别见 model_weights_folded.h、
 *     model_inference.c、board_vectors.h；
 *   - 本演示不接真实轨道电路 ADC，输入是预存/上位机发送的向量。
 */
#define PART_TM4C123GH6PM

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hw_types.h"
#include "hw_memmap.h"
#include "hw_gpio.h"
#include "hw_ints.h"
#include "sysctl.h"
#include "gpio.h"
#include "pin_map.h"
#include "uart.h"
#include "interrupt.h"
#include "pwm.h"

#include "uc1701.h"
#include "model_inference.h"
#include "board_vectors.h"
#include "font_name.h"

/* 板载 RGB LED：PF1 红、PF2 蓝、PF3 绿（bsp.c 里也有同名宏） */
#define RED_LED    GPIO_PIN_1
#define BLUE_LED   GPIO_PIN_2
#define GREEN_LED  GPIO_PIN_3

#define STATUS_GREEN  0
#define STATUS_RED    1
#define STATUS_BLUE   2

#define P_THRESHOLD   0.90f
#define E_THRESHOLD  (-6.0f)

/* 蜂鸣器：DY-TIVA-PB 的 SPWM = PC5 = M0PWM7，经 74HC1G14 驱动 BUZZER */
#define BUZZER_ENABLE   1
#define BUZZER_FREQ_HZ  2700

/* UART 接收环形缓冲与协议帧缓冲 */
#define RX_RING_SIZE   4096
#define RX_LINE_SIZE   4096
#define PROTOCOL_VALUES 600

static volatile uint8_t  rx_ring[RX_RING_SIZE];
static volatile uint16_t rx_head = 0;
static volatile uint16_t rx_tail = 0;

static char     rx_line[RX_LINE_SIZE];
static uint16_t rx_len = 0;
static uint8_t  rx_overflow = 0;
static float    rx_vec[PROTOCOL_VALUES];

/* 1 = 正常工作；0 = Python STOP 后的待机状态 */
static volatile uint8_t mcu_running = 1;

/* 当前预存向量编号，START 时用它恢复画面 */
static int current_vec = 0;

/* 关闭三色灯：PF1/PF2/PF3 全部输出低电平。 */
static void leds_off(void)
{
    GPIOPinWrite(GPIO_PORTF_BASE, RED_LED | BLUE_LED | GREEN_LED, 0);
}

/* 根据状态点亮对应 LED：绿=正常，红=故障，蓝=不确定。 */
static void set_leds(int status)
{
    uint8_t out = 0;
    if (status == STATUS_GREEN) {
        out = GREEN_LED;
    } else if (status == STATUS_RED) {
        out = RED_LED;
    } else {
        out = BLUE_LED;
    }
    GPIOPinWrite(GPIO_PORTF_BASE, RED_LED | BLUE_LED | GREEN_LED, out);
}

/* 初始化蜂鸣器 PWM：PC5 复用 M0PWM7，2.7 kHz，初始关闭输出。 */
static void buzzer_init(void)
{
#if BUZZER_ENABLE
    uint32_t period;

    SysCtlPeripheralEnable(SYSCTL_PERIPH_PWM0);
    SysCtlPeripheralEnable(SYSCTL_PERIPH_GPIOC);
    while (!SysCtlPeripheralReady(SYSCTL_PERIPH_PWM0)) {
    }
    while (!SysCtlPeripheralReady(SYSCTL_PERIPH_GPIOC)) {
    }

    GPIOPinConfigure(GPIO_PC5_M0PWM7);
    GPIOPinTypePWM(GPIO_PORTC_BASE, GPIO_PIN_5);

    PWMClockSet(PWM0_BASE, PWM_SYSCLK_DIV_64);
    PWMGenConfigure(PWM0_BASE, PWM_GEN_3,
                    PWM_GEN_MODE_DOWN | PWM_GEN_MODE_NO_SYNC);

    period = SysCtlClockGet() / 64 / BUZZER_FREQ_HZ;
    if (period < 2) {
        period = 2;
    }

    PWMGenPeriodSet(PWM0_BASE, PWM_GEN_3, period);
    PWMPulseWidthSet(PWM0_BASE, PWM_OUT_7, period / 2);
    PWMOutputState(PWM0_BASE, PWM_OUT_7_BIT, false);
    PWMGenEnable(PWM0_BASE, PWM_GEN_3);
#endif
}

/* 打开蜂鸣器 PWM 输出。 */
static void buzzer_on(void)
{
#if BUZZER_ENABLE
    PWMOutputState(PWM0_BASE, PWM_OUT_7_BIT, true);
#endif
}

/* 关闭蜂鸣器 PWM 输出。 */
static void buzzer_off(void)
{
#if BUZZER_ENABLE
    PWMOutputState(PWM0_BASE, PWM_OUT_7_BIT, false);
#endif
}

/* 短促鸣叫：80 ms 响、80 ms 停、80 ms 响。 */
static void buzzer_beep(void)
{
#if BUZZER_ENABLE
    uint32_t delay = SysCtlClockGet() / 1000 * 80 / 3;   /* ~80 ms */

    buzzer_on();
    SysCtlDelay(delay);
    buzzer_off();
    SysCtlDelay(delay);
    buzzer_on();
    SysCtlDelay(delay);
    buzzer_off();
#endif
}

/* 初始化 UART0：PA0/PA1，115200，8N1。 */
static void uart_init(void)
{
    SysCtlPeripheralEnable(SYSCTL_PERIPH_UART0);
    SysCtlPeripheralEnable(SYSCTL_PERIPH_GPIOA);
    while (!SysCtlPeripheralReady(SYSCTL_PERIPH_UART0)) {
    }
    while (!SysCtlPeripheralReady(SYSCTL_PERIPH_GPIOA)) {
    }
    GPIOPinConfigure(GPIO_PA0_U0RX);
    GPIOPinConfigure(GPIO_PA1_U0TX);
    GPIOPinTypeUART(GPIO_PORTA_BASE, GPIO_PIN_0 | GPIO_PIN_1);
    UARTConfigSetExpClk(UART0_BASE, SysCtlClockGet(), 115200,
                        UART_CONFIG_WLEN_8 | UART_CONFIG_STOP_ONE |
                        UART_CONFIG_PAR_NONE);
}

/* 阻塞式发送一个字符串。 */
static void uart_puts(const char *s)
{
    while (*s) {
        UARTCharPut(UART0_BASE, *s++);
    }
}

/* 使能 UART0 接收中断和 16 字节 FIFO。 */
static void uart_rx_init(void)
{
    UARTFIFOEnable(UART0_BASE);
    UARTIntClear(UART0_BASE, UART_INT_RX | UART_INT_RT);
    UARTIntEnable(UART0_BASE, UART_INT_RX | UART_INT_RT);
    IntEnable(INT_UART0);
    IntMasterEnable();
}

/* UART0 接收中断：只把字节塞进环形缓冲，解析放到主循环里做 */
void UART0_IRQHandler(void)
{
    uint32_t status = UARTIntStatus(UART0_BASE, true);
    UARTIntClear(UART0_BASE, status);

    while (UARTCharsAvail(UART0_BASE)) {
        int32_t c = UARTCharGetNonBlocking(UART0_BASE);
        if (c >= 0) {
            uint16_t next = (uint16_t)((rx_head + 1) % RX_RING_SIZE);
            if (next != rx_tail) {
                rx_ring[rx_head] = (uint8_t)c;
                rx_head = next;
            }
        }
    }
}

/* 上电打印 GPIOF 寄存器，便于排查 PF0/PF4 配置。 */
static void gpio_diag(void)
{
    char line[128];
    uint32_t lock  = HWREG(GPIO_PORTF_BASE + GPIO_O_LOCK);
    uint32_t cr    = HWREG(GPIO_PORTF_BASE + GPIO_O_CR);
    uint32_t afsel = HWREG(GPIO_PORTF_BASE + GPIO_O_AFSEL);
    uint32_t dir   = HWREG(GPIO_PORTF_BASE + GPIO_O_DIR);
    uint32_t pur   = HWREG(GPIO_PORTF_BASE + GPIO_O_PUR);
    uint32_t den   = HWREG(GPIO_PORTF_BASE + GPIO_O_DEN);
    uint32_t data  = HWREG(GPIO_PORTF_BASE + GPIO_O_DATA + (0xFFu << 2));

    sprintf(line,
            "GPIOF LOCK=%08X CR=%08X AFSEL=%08X DIR=%08X PUR=%08X DEN=%08X DATA=%08X\r\n",
            (unsigned)lock, (unsigned)cr, (unsigned)afsel, (unsigned)dir,
            (unsigned)pur, (unsigned)den, (unsigned)data);
    uart_puts(line);
}

static uint8_t key_last = 0x11;   /* PF0 | PF4, high when released */

/* 检测按键下降沿，并做约 15 ms 消抖。 */
static int key_falling_edge(uint8_t pin, uint8_t keys)
{
    if ((key_last & pin) && !(keys & pin)) {
        /* 80 MHz 下 SysCtlDelay(N) 约 3N 周期，/200 约 15 ms。 */
        SysCtlDelay(SysCtlClockGet() / 200);
        if (!(GPIOPinRead(GPIO_PORTF_BASE, pin) & pin)) {
            return 1;
        }
    }
    return 0;
}

/* 打印 PF0/PF4 当前电平，供网页/串口观测。 */
static void print_key_state(void)
{
    uint32_t keys = GPIOPinRead(GPIO_PORTF_BASE, GPIO_PIN_0 | GPIO_PIN_4);

    uart_puts("PF0=");
    uart_puts((keys & GPIO_PIN_0) ? "HIGH " : "LOW ");
    uart_puts("PF4=");
    uart_puts((keys & GPIO_PIN_4) ? "HIGH\r\n" : "LOW\r\n");
}

/* 把状态编号转成 LCD/串口用的短字符串。 */
static const char *status_text(int status)
{
    if (status == STATUS_GREEN) return "NORMAL";
    if (status == STATUS_RED)   return "FAULT";
    return "CHECK";
}

/* 对 600 维原始向量推理，返回状态并输出类别/置信度/energy。 */
static int classify(const float *x, int *pred_out, float *pmax_out, float *energy_out)
{
    float logits[MLP_OUTPUT_DIM];
    float probs[MLP_OUTPUT_DIM];
    int pred;
    float pmax;
    float energy;
    int status;

    mlp_forward(x, logits);
    mlp_softmax(logits, probs);
    pred = mlp_argmax(logits);
    pmax = probs[pred];
    energy = mlp_energy(logits);

    if ((pmax < P_THRESHOLD) || (energy > E_THRESHOLD)) {
        status = STATUS_BLUE;
    } else if (pred == 0) {
        status = STATUS_GREEN;
    } else {
        status = STATUS_RED;
    }

    if (pred_out)   *pred_out = pred;
    if (pmax_out)   *pmax_out = pmax;
    if (energy_out) *energy_out = energy;
    return status;
}

/* 显示预存向量页面：VEC、PRED、CONF，并更新 LED/蜂鸣器。 */
static void draw_model_page(int idx)
{
    char buf[20];
    int pred;
    float pmax;
    float energy;
    int status;
    int conf10;

    status = classify(BOARD_VECTORS[idx], &pred, &pmax, &energy);
    set_leds(status);
    conf10 = (int)(pmax * 1000.0f + 0.5f);

    UC1701Clear();
    UC1701CharDispaly(0, 0, "ZPW-2000A DIAG");
    sprintf(buf, "VEC%d:%s", idx, BOARD_VECTOR_NAMES[idx]);
    UC1701CharDispaly(1, 0, buf);
    sprintf(buf, "PRED:%d %s", pred, status_text(status));
    UC1701CharDispaly(2, 0, buf);
    sprintf(buf, "CONF:%d.%d%%", conf10 / 10, conf10 % 10);
    UC1701CharDispaly(3, 0, buf);

    {
        char line[80];
        int e10 = (int)(energy * 10.0f);
        int e_abs = (e10 < 0) ? -e10 : e10;
        sprintf(line, "VEC%d %s pred=%d pmax=%d.%d%% energy=%s%d.%d status=%s\r\n",
                idx, BOARD_VECTOR_NAMES[idx], pred,
                conf10 / 10, conf10 % 10,
                (e10 < 0) ? "-" : "", e_abs / 10, e_abs % 10,
                status_text(status));
        uart_puts(line);
    }

    if (status != STATUS_GREEN) {
        buzzer_beep();
    }
}

/* 显示信息页（16×16 汉字 + 型号）。 */
static void draw_name_page(void)
{
    UC1701Clear();
    UC1701ChineseDispaly(0, 0, 7, (char *)Font_Name);
    UC1701ChineseDispaly(1, 0, 3, (char *)(Font_Name + 224));
    UC1701CharDispaly(2, 0, "ZPW-2000A DIAG");
    UC1701CharDispaly(3, 0, "MODEL: TINY-MLP");
}

/* 串口收到一条 600 维数据并推理后，显示 SEQ/类别/置信度 */
static void draw_uart_page(uint32_t seq, int pred, float pmax, int status)
{
    char buf[20];
    int conf10 = (int)(pmax * 1000.0f + 0.5f);

    set_leds(status);
    UC1701Clear();
    UC1701CharDispaly(0, 0, "ZPW-2000A UART");
    sprintf(buf, "SEQ:%lu", (unsigned long)seq);
    UC1701CharDispaly(1, 0, buf);
    sprintf(buf, "PRED:%d %s", pred, status_text(status));
    UC1701CharDispaly(2, 0, buf);
    sprintf(buf, "CONF:%d.%d%%", conf10 / 10, conf10 % 10);
    UC1701CharDispaly(3, 0, buf);
}

/* ===================== UART 协议：START / STOP / PING / DATA ===================== */

/* 回一行 ERR,<seq>,<code>。 */
static void send_error(uint32_t seq, const char *code)
{
    char buf[48];
    sprintf(buf, "ERR,%lu,%s\r\n", (unsigned long)seq, code);
    uart_puts(buf);
}

/* Python 发 STOP 后进入待机：灭灯、关蜂鸣器、LCD 显示 STANDBY。 */
static void mcu_standby(void)
{
    mcu_running = 0;
    leds_off();
    buzzer_off();
    UC1701Clear();
    UC1701CharDispaly(0, 0, "ZPW-2000A");
    UC1701CharDispaly(1, 0, "STANDBY");
    UC1701CharDispaly(2, 0, "WAIT START");
    UC1701CharDispaly(3, 0, " ");
    uart_puts("ACK,STOP\r\n");
}

/* Python 发 START 后恢复工作：重画当前向量、回 ACK。 */
static void mcu_activate(void)
{
    mcu_running = 1;
    draw_model_page(current_vec);
    uart_puts("ACK,START\r\n");
}

/*
 * 数据帧：
 *   DATA,<seq>,<600个0..701整数>,<checksum>\n
 * checksum = (seq + sum(values)) & 0xFFFFFFFF，十六进制输出。
 */
static void parse_data_line(char *line)
{
    char *p = line + 5;   /* 跳过 "DATA," */
    char *end;
    uint32_t seq;
    uint32_t sum;
    uint32_t checksum;
    int i;

    seq = (uint32_t)strtoul(p, &end, 10);
    if (end == p || *end != ',') {
        send_error(0, "BADSEQ");
        return;
    }

    if (!mcu_running) {
        send_error(seq, "NOTRUN");
        return;
    }

    p = end + 1;
    sum = seq;

    for (i = 0; i < PROTOCOL_VALUES; i++) {
        long v = strtol(p, &end, 10);

        if (end == p || v < 0 || v > 701) {
            send_error(seq, "BADVAL");
            return;
        }

        rx_vec[i] = (float)v;
        sum += (uint32_t)v;
        p = end;

        if (i < PROTOCOL_VALUES - 1) {
            if (*p != ',') {
                send_error(seq, "BADLEN");
                return;
            }
            p++;
        }
    }

    if (*p != ',') {
        send_error(seq, "BADLEN");
        return;
    }
    p++;

    checksum = (uint32_t)strtoul(p, &end, 0);
    if (end == p || (*end != '\0' && *end != '\r')) {
        send_error(seq, "BADSUM");
        return;
    }
    if ((sum & 0xFFFFFFFFu) != checksum) {
        send_error(seq, "BADSUM");
        return;
    }

    {
        int pred;
        float pmax;
        float energy;
        int status;
        char buf[48];
        int pmax_milli;
        int ecenti;

        status = classify(rx_vec, &pred, &pmax, &energy);
        draw_uart_page(seq, pred, pmax, status);

        pmax_milli = (int)(pmax * 1000.0f + 0.5f);
        ecenti = (int)(energy * 100.0f + (energy >= 0.0f ? 0.5f : -0.5f));

        sprintf(buf, "RX,%lu,%d,%d,%d,%s\r\n",
                (unsigned long)seq, pred, pmax_milli, ecenti, status_text(status));
        uart_puts(buf);

        if (status != STATUS_GREEN) {
            buzzer_beep();
        }
    }
}

/* 主循环轮询 UART 缓冲，分发 START/STOP/PING/BEEP/DATA。 */
static void uart_protocol_poll(void)
{
    uint8_t c;

    while (rx_tail != rx_head) {
        c = rx_ring[rx_tail];
        rx_tail = (uint16_t)((rx_tail + 1) % RX_RING_SIZE);

        if (c == '\r') {
            continue;
        }

        if (c == '\n') {
            rx_line[rx_len] = '\0';

            if (rx_overflow) {
                send_error(0, "BADLEN");
            } else if (strcmp(rx_line, "START") == 0) {
                mcu_activate();
            } else if (strcmp(rx_line, "STOP") == 0) {
                mcu_standby();
            } else if (strcmp(rx_line, "PING") == 0) {
                uart_puts("PONG\r\n");
            } else if (strcmp(rx_line, "BEEP") == 0) {
                buzzer_beep();
                uart_puts("ACK,BEEP\r\n");
            } else if (strncmp(rx_line, "DATA,", 5) == 0) {
                parse_data_line(rx_line);
            }

            rx_len = 0;
            rx_overflow = 0;
        } else if (rx_len < RX_LINE_SIZE - 1) {
            rx_line[rx_len++] = (char)c;
        } else {
            rx_overflow = 1;
        }
    }
}

/* 主程序：时钟、GPIO、蜂鸣器、LCD、UART 初始化后进入主循环。 */
int main(void)
{
    int current_page = 0;   /* 0 = model, 1 = name/model info */

    /* 80 MHz：16 MHz 晶振，PLL 400 MHz，5 分频 */
    SysCtlClockSet(SYSCTL_SYSDIV_5 | SYSCTL_USE_PLL |
                   SYSCTL_OSC_MAIN | SYSCTL_XTAL_16MHZ);

    uart_init();
    uart_rx_init();
    uart_puts("BOOT ZPW-2000A TINY-MLP\r\n");

    /* 板载 RGB LED：PF1 红、PF2 蓝、PF3 绿。 */
    SysCtlPeripheralEnable(SYSCTL_PERIPH_GPIOF);
    while (!SysCtlPeripheralReady(SYSCTL_PERIPH_GPIOF)) {
    }
    GPIOPinTypeGPIOOutput(GPIO_PORTF_BASE, RED_LED | BLUE_LED | GREEN_LED);
    leds_off();

    /* 板载按键：PF0(SW2)、PF4(SW1)，低有效，内部弱上拉。 */
    /* PF0 默认锁定为 NMI，配置 GPIO 前先解锁并 commit。 */
    HWREG(GPIO_PORTF_BASE + GPIO_O_LOCK) = GPIO_LOCK_KEY;
    HWREG(GPIO_PORTF_BASE + GPIO_O_CR) |= GPIO_PIN_0;
    HWREG(GPIO_PORTF_BASE + GPIO_O_LOCK) = 0;

    GPIOPinTypeGPIOInput(GPIO_PORTF_BASE, GPIO_PIN_0 | GPIO_PIN_4);
    GPIOPadConfigSet(GPIO_PORTF_BASE, GPIO_PIN_0 | GPIO_PIN_4,
                     GPIO_STRENGTH_2MA, GPIO_PIN_TYPE_STD_WPU);

    buzzer_init();
    gpio_diag();
    key_last = GPIOPinRead(GPIO_PORTF_BASE, GPIO_PIN_0 | GPIO_PIN_4) &
               (GPIO_PIN_0 | GPIO_PIN_4);

    UC1701Init(60000);
    uart_puts("LCD MIT driver\r\n");
    draw_model_page(current_vec);
    uart_puts("LOOP START\r\n");

    {
        uint32_t loop_count = 0;
        uint8_t keys;

        while (1) {
            uart_protocol_poll();

            if (!mcu_running) {
                continue;
            }

            keys = GPIOPinRead(GPIO_PORTF_BASE, GPIO_PIN_0 | GPIO_PIN_4) &
                   (GPIO_PIN_0 | GPIO_PIN_4);

            if (key_falling_edge(GPIO_PIN_4, keys)) {
                uart_puts("KEY PF4\r\n");
                current_vec = (current_vec + 1) % BOARD_VECTOR_COUNT;
                current_page = 0;
                draw_model_page(current_vec);
            }

            if (key_falling_edge(GPIO_PIN_0, keys)) {
                uart_puts("KEY PF0\r\n");
                current_page = 1 - current_page;
                if (current_page == 0) {
                    draw_model_page(current_vec);
                } else {
                    draw_name_page();
                }
            }

            /* 页面绘制后重新读一次，松开按键后可重新触发边沿。 */
            key_last = GPIOPinRead(GPIO_PORTF_BASE, GPIO_PIN_0 | GPIO_PIN_4) &
                       (GPIO_PIN_0 | GPIO_PIN_4);

            if (++loop_count >= 500000u) {
                loop_count = 0;
                uart_puts("HB ");
                print_key_state();
            }
        }
    }
}
