/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 TM4C123 Tiny MLP Track Circuit Demo contributors
 *
 * Minimal UC1701 128x64 text driver for TM4C123GH6PM.
 *
 * This is an independent implementation written from the UC1701 command
 * set and the known board wiring.  It is not derived from the vendor/course
 * driver that previously occupied this filename.
 *
 * Wiring:
 *   SSI2: PB4 = SCLK, PB7 = MOSI
 *   PA5  = CS   (active low)
 *   PB3  = CD   (0 = command, 1 = data)
 *
 * Display geometry:
 *   128x64 pixels, 8 pages (0..7), 132 controller columns (2..133 used).
 *   ASCII: 8x16 pixels, two pages per character.
 *   Chinese: 16x16 pixels, two pages per character.
 */

#define PART_TM4C123GH6PM

#include <stdint.h>
#include <stdbool.h>

#include "hw_memmap.h"
#include "gpio.h"
#include "pin_map.h"
#include "sysctl.h"
#include "ssi.h"

#include "uc1701.h"
#include "uc1701_font_ascii.h"

#define LCD_CS_BASE   GPIO_PORTA_BASE
#define LCD_CS_PIN    GPIO_PIN_5

#define LCD_CD_BASE   GPIO_PORTB_BASE
#define LCD_CD_PIN    GPIO_PIN_3

/* Panel is 128 pixels wide, but the UC1701 has 132 columns.  The original
 * module wires the visible area starting at controller column 2, hence the
 * +2 offset in lcd_set_addr(). */
#define LCD_COL_OFFSET 2
#define LCD_PAGES      8
#define LCD_COLUMNS    132

static void lcd_delay_ms(uint32_t ms)
{
    /* SysCtlDelay() counts 3 CPU cycles per loop on this core. */
    if (ms != 0U) {
        SysCtlDelay((SysCtlClockGet() / 3000U) * ms);
    }
}

static void lcd_cs(bool active)
{
    GPIOPinWrite(LCD_CS_BASE, LCD_CS_PIN, active ? 0U : LCD_CS_PIN);
}

static void lcd_cd(bool data)
{
    GPIOPinWrite(LCD_CD_BASE, LCD_CD_PIN, data ? LCD_CD_PIN : 0U);
}

static void lcd_write_byte(uint8_t value, bool data)
{
    lcd_cs(true);
    lcd_cd(data);
    SSIDataPut(SSI2_BASE, (uint32_t)value);
    while (SSIBusy(SSI2_BASE)) {
    }
    lcd_cs(false);
}

static void lcd_cmd(uint8_t command)
{
    lcd_write_byte(command, false);
}

static void lcd_data(uint8_t value)
{
    lcd_write_byte(value, true);
}

static void lcd_set_addr(uint8_t page, uint8_t column)
{
    uint8_t c = (uint8_t)(column + LCD_COL_OFFSET);

    lcd_cmd((uint8_t)(UC1701_CMD_SET_PAGE | (page & 0x0FU)));
    lcd_cmd((uint8_t)(UC1701_CMD_SET_COL_MSB | ((c >> 4) & 0x0FU)));
    lcd_cmd((uint8_t)(UC1701_CMD_SET_COL_LSB | (c & 0x0FU)));
}

void UC1701Init(uint32_t spi_clock_hz)
{
    SysCtlPeripheralEnable(SYSCTL_PERIPH_GPIOA);
    SysCtlPeripheralEnable(SYSCTL_PERIPH_GPIOB);
    SysCtlPeripheralEnable(SYSCTL_PERIPH_SSI2);

    GPIOPinTypeGPIOOutput(LCD_CS_BASE, LCD_CS_PIN);
    GPIOPinTypeGPIOOutput(LCD_CD_BASE, LCD_CD_PIN);

    GPIOPinConfigure(GPIO_PB4_SSI2CLK);
    GPIOPinConfigure(GPIO_PB7_SSI2TX);
    GPIOPinTypeSSI(GPIO_PORTB_BASE, GPIO_PIN_4 | GPIO_PIN_7);

    SSIConfigSetExpClk(SSI2_BASE, SysCtlClockGet(),
                       SSI_FRF_MOTO_MODE_3, SSI_MODE_MASTER,
                       spi_clock_hz, 8);
    SSIEnable(SSI2_BASE);

    lcd_cs(false);
    lcd_cd(false);

    lcd_cmd(UC1701_CMD_RESET);
    lcd_delay_ms(200);

    lcd_cmd(UC1701_CMD_ADV_PROGRAM);
    lcd_cmd(0x93);                    /* panel-specific program control */
    lcd_cmd(UC1701_CMD_SEG_REVERSE);
    lcd_cmd(UC1701_CMD_COM_REVERSE);
    lcd_cmd(UC1701_CMD_POWER_CONTROL);
    lcd_cmd(UC1701_CMD_BIAS_1_7);
    lcd_cmd(UC1701_CMD_SET_VOLUME);
    lcd_data(0x1F);                   /* contrast */
    lcd_cmd(UC1701_CMD_DISPLAY_ON);
}

void UC1701Clear(void)
{
    uint8_t page;
    uint16_t column;

    for (page = 0; page < LCD_PAGES; page++) {
        lcd_cmd((uint8_t)(UC1701_CMD_SET_PAGE | page));
        lcd_cmd(UC1701_CMD_SET_COL_MSB | 0x00);
        lcd_cmd(UC1701_CMD_SET_COL_LSB | 0x00);
        for (column = 0; column < LCD_COLUMNS; column++) {
            lcd_data(0x00);
        }
    }
}

static void lcd_draw_ascii(uint8_t line, uint8_t row, char ch)
{
    uint8_t i;
    uint8_t c = (uint8_t)ch;
    const uint8_t *glyph;

    if ((c < 32U) || (c > 126U)) {
        c = (uint8_t)'?';
    }
    glyph = &UC1701_ASCII_8X16[(c - 32U) * 16U];

    /* Page 0: top 8 rows. */
    for (i = 0; i < 8U; i++) {
        lcd_set_addr((uint8_t)(line * 2U),
                     (uint8_t)(129 - (row * 8U) - i));
        lcd_data(glyph[i]);
    }

    /* Page 1: bottom 8 rows. */
    for (i = 0; i < 8U; i++) {
        lcd_set_addr((uint8_t)((line * 2U) + 1U),
                     (uint8_t)(129 - (row * 8U) - i));
        lcd_data(glyph[8U + i]);
    }
}

void UC1701CharDispaly(uint8_t line, uint8_t row, const char *text)
{
    if (text == 0) {
        return;
    }

    while (*text != '\0') {
        lcd_draw_ascii(line, row, *text);
        text++;
        row++;
        if (row > 15U) {
            row = 0U;
            line++;
            if (line > 3U) {
                break;
            }
        }
    }
}

void UC1701ChineseDispaly(uint8_t line, uint8_t row, uint8_t count,
                          const char *glyphs)
{
    uint8_t i;
    uint8_t j;

    if (glyphs == 0) {
        return;
    }

    for (j = 0; j < count; j++) {
        const uint8_t *g = (const uint8_t *)&glyphs[(uint32_t)j * 32U];

        /* Upper page: first 16 bytes of this 16x16 glyph. */
        for (i = 0; i < 16U; i++) {
            lcd_set_addr((uint8_t)(line * 2U),
                         (uint8_t)(129 - (row * 8U) - i));
            lcd_data(g[i]);
        }

        /* Lower page: next 16 bytes. */
        for (i = 0; i < 16U; i++) {
            lcd_set_addr((uint8_t)((line * 2U) + 1U),
                         (uint8_t)(129 - (row * 8U) - i));
            lcd_data(g[16U + i]);
        }

        row = (uint8_t)(row + 2U);
        if (row > 14U) {
            line++;
            if (line > 3U) {
                break;
            }
        }
    }
}