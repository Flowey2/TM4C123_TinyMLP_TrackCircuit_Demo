/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 TM4C123 Tiny MLP Track Circuit Demo contributors
 */

#ifndef UC1701_H
#define UC1701_H

#include <stdint.h>
#include "hw_uc1701.h"

/*
 * Minimal UC1701 128x64 text driver.
 *
 * The public API is intentionally the same four calls used by main.c:
 *   UC1701Init(), UC1701Clear(), UC1701CharDispaly(),
 *   UC1701ChineseDispaly().
 *
 * This implementation is MIT-licensed project code.  The ASCII glyph table
 * is generated from DejaVu Sans Mono; the Chinese glyph array is generated
 * from Noto Sans SC.
 */

void UC1701Init(uint32_t spi_clock_hz);
void UC1701Clear(void);
void UC1701CharDispaly(uint8_t line, uint8_t row, const char *text);
void UC1701ChineseDispaly(uint8_t line, uint8_t row, uint8_t count,
                          const char *glyphs);

#endif /* UC1701_H */