/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 TM4C123 Tiny MLP Track Circuit Demo contributors
 */

#ifndef HW_UC1701_H
#define HW_UC1701_H

/*
 * UC1701 command bytes.
 *
 * These are hardware command values from the UC1701 datasheet; they are
 * facts, not copied driver code.  The panel used by this project is a
 * 128x64 UC1701 module wired to SSI2 (PB4/PB7), PA5 (CS) and PB3 (CD).
 */

#define UC1701_CMD_DISPLAY_OFF      0xAE
#define UC1701_CMD_DISPLAY_ON       0xAF
#define UC1701_CMD_SET_START_LINE   0x40

#define UC1701_CMD_SET_PAGE         0xB0
#define UC1701_CMD_SET_COL_MSB      0x10
#define UC1701_CMD_SET_COL_LSB      0x00

#define UC1701_CMD_SEG_NORMAL       0xA0
#define UC1701_CMD_SEG_REVERSE      0xA1
#define UC1701_CMD_COM_NORMAL       0xC0
#define UC1701_CMD_COM_REVERSE      0xC8

#define UC1701_CMD_POWER_CONTROL    0x2F
#define UC1701_CMD_BIAS_1_7         0xA2
#define UC1701_CMD_BIAS_1_9         0xA3
#define UC1701_CMD_SET_VOLUME       0x81
#define UC1701_CMD_RESET            0xE2
#define UC1701_CMD_ADV_PROGRAM      0xFA

#endif /* HW_UC1701_H */