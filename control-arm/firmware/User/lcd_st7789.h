/**
  ******************************************************************************
  * @file    lcd_st7789.h
  * @brief   达妙 MC02 板载 1.69 寸 ST7789V2 (280x240) 高速无闪烁缓冲驱动
  ******************************************************************************
  */

#ifndef __LCD_ST7789_H__
#define __LCD_ST7789_H__

#include "main.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LCD_W  280U
#define LCD_H  240U

/* 现代深色工业仪表盘 RGB565 配色方案 (与网页控制面板视觉统一) */
#define LCD_COL_BG          0x0842U  /* 深空灰黑背景 #0B0E14 */
#define LCD_COL_ROW_ALT     0x1084U  /* 交替行微亮底色 #111421 */
#define LCD_COL_HEADER      0x10C6U  /* 顶栏/底栏深蓝灰 #131932 */
#define LCD_COL_CARD        0x10A5U  /* 诊断卡片底色 */
#define LCD_COL_BORDER      0x298BU  /* 边框分割线 #2A314A */
#define LCD_COL_WHITE       0xFFFFU  /* 纯白主数值 */
#define LCD_COL_DIM         0x8C73U  /* 次级灰蓝标签 */
#define LCD_COL_BLUE        0x4C7FU  /* 科技蓝 #4F8CFF */
#define LCD_COL_GREEN       0x268EU  /* 使能/正常翠绿 #26D074 */
#define LCD_COL_DARK_GREEN  0x0A25U  /* 使能徽章深绿底 */
#define LCD_COL_AMBER       0xFD80U  /* 警告琥珀黄 #FFB200 */
#define LCD_COL_RED         0xF986U  /* 告警/急停珊瑚红 #FF3131 */
#define LCD_COL_DARK_RED    0x4082U  /* 急停深红底 */
#define LCD_COL_CYAN        0x26BFU  /* 卡尔曼青色 #22D3EE */
#define LCD_COL_PURPLE      0xA4DFU  /* 紫罗兰 #A78BFA */
#define LCD_COL_PINK        0xF3B6U  /* 品红 #F472B6 */
#define LCD_COL_ORANGE      0xFCC2U  /* 活力橙 #F59E0B */

void lcd_st7789_init(void);

void lcd_fill_rect(uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint16_t color);

void lcd_draw_hline(uint16_t x, uint16_t y, uint16_t w, uint16_t color);

void lcd_draw_rect_outline(uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint16_t color);

/**
  * @brief 单帧缓冲无闪烁绘制 6x12 ASCII 字符串 (一次 SPI 连续突发写入，消除擦除闪烁)
  */
void lcd_draw_str12(uint16_t x, uint16_t y, const char *str, uint16_t fg, uint16_t bg);

/**
  * @brief 单帧缓冲无闪烁绘制 8x16 ASCII 字符串
  */
void lcd_draw_str16(uint16_t x, uint16_t y, const char *str, uint16_t fg, uint16_t bg);

/**
  * @brief 单帧缓冲无闪烁绘制 16x16 内置汉字序列 (传入 lcd_cn16_table 枚举索引数组)
  */
void lcd_draw_cn16_seq(uint16_t x, uint16_t y, const uint8_t *cn_ids, uint8_t count, uint16_t fg, uint16_t bg);

/**
  * @brief 单帧缓冲无闪烁绘制关节双向角度条 + 目标游标 (-180° ~ +180°)
  */
void lcd_draw_angle_bar(uint16_t x, uint16_t y, uint16_t w, uint16_t h,
                        float actual_deg, float target_deg,
                        uint8_t enabled, uint16_t bar_col, uint16_t row_bg);

/**
  * @brief 单列原子缓冲绘制实时示波器扫描线 (零闪烁滚动波形图)
  */
void lcd_draw_scope_col(uint16_t x, uint16_t y, uint16_t h,
                        int16_t y_tgt, int16_t y_act, int16_t y_tor,
                        uint8_t is_cursor);

#ifdef __cplusplus
}
#endif

#endif /* __LCD_ST7789_H__ */
