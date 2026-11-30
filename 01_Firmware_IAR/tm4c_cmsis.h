#ifndef __TM4C_CMSIS_H__
#define __TM4C_CMSIS_H__

/*
 * Compatibility wrapper.
 *
 * The original TI/Luminary tm4c_cmsis.h has been replaced by the smaller
 * MIT-licensed tm4c_irq.h.  Keeping this filename means bsp.c and
 * startup_tm4c.c do not need to change.
 *
 * To restore the original header, copy
 * _open_source_private/original_tm4c_cmsis_20261130/tm4c_cmsis.h
 * over this file.
 */
#include "tm4c_irq.h"

#endif /* __TM4C_CMSIS_H__ */