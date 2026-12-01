/**
  ******************************************************************************
  * @file    lcd_st7789.c
  * @brief   达妙 MC02 板载 ST7789V2 (280x240, 横屏偏移 X+20) 高速块传输驱动实现
  ******************************************************************************
  */

#include "lcd_st7789.h"
#include "lcd_font_ascii.h"
#include "spi.h"
#include <string.h>

#define LCD_CS_LOW()   HAL_GPIO_WritePin(LCD_CS_GPIO_Port, LCD_CS_Pin, GPIO_PIN_RESET)
#define LCD_CS_HIGH()  HAL_GPIO_WritePin(LCD_CS_GPIO_Port, LCD_CS_Pin, GPIO_PIN_SET)
#define LCD_DC_CMD()   HAL_GPIO_WritePin(LCD_DC_GPIO_Port, LCD_DC_Pin, GPIO_PIN_RESET)
#define LCD_DC_DATA()  HAL_GPIO_WritePin(LCD_DC_GPIO_Port, LCD_DC_Pin, GPIO_PIN_SET)
#define LCD_RES_LOW()  HAL_GPIO_WritePin(LCD_RES_GPIO_Port, LCD_RES_Pin, GPIO_PIN_RESET)
#define LCD_RES_HIGH() HAL_GPIO_WritePin(LCD_RES_GPIO_Port, LCD_RES_Pin, GPIO_PIN_SET)
#define LCD_BLK_ON()   HAL_GPIO_WritePin(LCD_BLK_GPIO_Port, LCD_BLK_Pin, GPIO_PIN_SET)
#define LCD_BLK_OFF()  HAL_GPIO_WritePin(LCD_BLK_GPIO_Port, LCD_BLK_Pin, GPIO_PIN_RESET)

/* 局部小块像素缓冲区：足以容纳整行 280x16 字符串 (280 * 16 * 2 = 8960 Bytes)，实现 100% 零闪烁原子刷字 */
static uint8_t s_tile_buf[LCD_W * 16U * 2U];

static void lcd_write_cmd(uint8_t reg)
{
    LCD_DC_CMD();
    LCD_CS_LOW();
    HAL_SPI_Transmit(&hspi1, &reg, 1U, 10U);
    LCD_CS_HIGH();
    LCD_DC_DATA();
}

static void lcd_write_u8(uint8_t dat)
{
    LCD_DC_DATA();
    LCD_CS_LOW();
    HAL_SPI_Transmit(&hspi1, &dat, 1U, 10U);
    LCD_CS_HIGH();
}

static void lcd_write_burst(const uint8_t *buf, uint16_t len)
{
    if (len == 0U) return;
    LCD_DC_DATA();
    LCD_CS_LOW();
    HAL_SPI_Transmit(&hspi1, (uint8_t *)buf, len, 25U);
    LCD_CS_HIGH();
}

static void lcd_set_window(uint16_t x1, uint16_t y1, uint16_t x2, uint16_t y2)
{
    /* USE_HORIZONTAL == 2 (280x240 横屏)，ST7789V2 显存列偏移 +20 */
    uint8_t col_data[4] = {
        (uint8_t)((x1 + 20U) >> 8), (uint8_t)((x1 + 20U) & 0xFFU),
        (uint8_t)((x2 + 20U) >> 8), (uint8_t)((x2 + 20U) & 0xFFU)
    };
    uint8_t row_data[4] = {
        (uint8_t)(y1 >> 8), (uint8_t)(y1 & 0xFFU),
        (uint8_t)(y2 >> 8), (uint8_t)(y2 & 0xFFU)
    };

    lcd_write_cmd(0x2AU);
    lcd_write_burst(col_data, 4U);
    lcd_write_cmd(0x2BU);
    lcd_write_burst(row_data, 4U);
    lcd_write_cmd(0x2CU);
}

void lcd_fill_rect(uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint16_t color)
{
    if (x >= LCD_W || y >= LCD_H || w == 0U || h == 0U) return;
    if (x + w > LCD_W) w = LCD_W - x;
    if (y + h > LCD_H) h = LCD_H - y;

    const uint8_t hi = (uint8_t)(color >> 8);
    const uint8_t lo = (uint8_t)(color & 0xFFU);

    uint32_t total_px = (uint32_t)w * (uint32_t)h;
    uint32_t max_chunk_px = sizeof(s_tile_buf) / 2U;
    uint32_t fill_px = (total_px < max_chunk_px) ? total_px : max_chunk_px;

    for (uint32_t i = 0; i < fill_px; i++) {
        s_tile_buf[i * 2U]      = hi;
        s_tile_buf[i * 2U + 1U] = lo;
    }

    lcd_set_window(x, y, x + w - 1U, y + h - 1U);
    LCD_DC_DATA();
    LCD_CS_LOW();
    while (total_px > 0U) {
        uint32_t send_px = (total_px > max_chunk_px) ? max_chunk_px : total_px;
        HAL_SPI_Transmit(&hspi1, s_tile_buf, (uint16_t)(send_px * 2U), 50U);
        total_px -= send_px;
    }
    LCD_CS_HIGH();
}

void lcd_draw_hline(uint16_t x, uint16_t y, uint16_t w, uint16_t color)
{
    lcd_fill_rect(x, y, w, 1U, color);
}

void lcd_draw_rect_outline(uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint16_t color)
{
    if (w < 2U || h < 2U) return;
    lcd_fill_rect(x, y, w, 1U, color);
    lcd_fill_rect(x, y + h - 1U, w, 1U, color);
    lcd_fill_rect(x, y, 1U, h, color);
    lcd_fill_rect(x + w - 1U, y, 1U, h, color);
}

void lcd_draw_str12(uint16_t x, uint16_t y, const char *str, uint16_t fg, uint16_t bg)
{
    if (str == NULL || x >= LCD_W || y + 12U > LCD_H) return;
    uint16_t len = (uint16_t)strlen(str);
    if (len == 0U) return;
    if (x + len * 6U > LCD_W) {
        len = (LCD_W - x) / 6U;
        if (len == 0U) return;
    }

    const uint16_t total_w = len * 6U;
    const uint8_t fg_hi = (uint8_t)(fg >> 8), fg_lo = (uint8_t)(fg & 0xFFU);
    const uint8_t bg_hi = (uint8_t)(bg >> 8), bg_lo = (uint8_t)(bg & 0xFFU);

    for (uint16_t row = 0; row < 12U; row++) {
        uint8_t *dst = &s_tile_buf[row * total_w * 2U];
        for (uint16_t c = 0; c < len; c++) {
            uint8_t ch = (uint8_t)str[c];
            if (ch < ' ' || ch > '~') ch = ' ';
            uint8_t bits = ascii_1206[ch - ' '][row];
            for (uint8_t col = 0; col < 6U; col++) {
                if (bits & (1U << col)) {
                    *dst++ = fg_hi;
                    *dst++ = fg_lo;
                } else {
                    *dst++ = bg_hi;
                    *dst++ = bg_lo;
                }
            }
        }
    }

    lcd_set_window(x, y, x + total_w - 1U, y + 11U);
    lcd_write_burst(s_tile_buf, total_w * 12U * 2U);
}

void lcd_draw_str16(uint16_t x, uint16_t y, const char *str, uint16_t fg, uint16_t bg)
{
    if (str == NULL || x >= LCD_W || y + 16U > LCD_H) return;
    uint16_t len = (uint16_t)strlen(str);
    if (len == 0U) return;
    if (x + len * 8U > LCD_W) {
        len = (LCD_W - x) / 8U;
        if (len == 0U) return;
    }

    const uint16_t total_w = len * 8U;
    const uint8_t fg_hi = (uint8_t)(fg >> 8), fg_lo = (uint8_t)(fg & 0xFFU);
    const uint8_t bg_hi = (uint8_t)(bg >> 8), bg_lo = (uint8_t)(bg & 0xFFU);

    for (uint16_t row = 0; row < 16U; row++) {
        uint8_t *dst = &s_tile_buf[row * total_w * 2U];
        for (uint16_t c = 0; c < len; c++) {
            uint8_t ch = (uint8_t)str[c];
            if (ch < ' ' || ch > '~') ch = ' ';
            uint8_t bits = ascii_1608[ch - ' '][row];
            for (uint8_t col = 0; col < 8U; col++) {
                if (bits & (1U << col)) {
                    *dst++ = fg_hi;
                    *dst++ = fg_lo;
                } else {
                    *dst++ = bg_hi;
                    *dst++ = bg_lo;
                }
            }
        }
    }

    lcd_set_window(x, y, x + total_w - 1U, y + 15U);
    lcd_write_burst(s_tile_buf, total_w * 16U * 2U);
}

void lcd_draw_cn16_seq(uint16_t x, uint16_t y, const uint8_t *cn_ids, uint8_t count, uint16_t fg, uint16_t bg)
{
    if (cn_ids == NULL || count == 0U || x >= LCD_W || y + 16U > LCD_H) return;
    if (x + (uint16_t)count * 16U > LCD_W) {
        count = (uint8_t)((LCD_W - x) / 16U);
        if (count == 0U) return;
    }

    const uint16_t total_w = (uint16_t)count * 16U;
    const uint8_t fg_hi = (uint8_t)(fg >> 8), fg_lo = (uint8_t)(fg & 0xFFU);
    const uint8_t bg_hi = (uint8_t)(bg >> 8), bg_lo = (uint8_t)(bg & 0xFFU);

    for (uint16_t row = 0; row < 16U; row++) {
        uint8_t *dst = &s_tile_buf[row * total_w * 2U];
        for (uint8_t c = 0; c < count; c++) {
            uint8_t id = cn_ids[c];
            const uint8_t *msk = (id < CN_COUNT) ? lcd_cn16_table[id].msk : lcd_cn16_table[0].msk;
            for (uint8_t bx = 0; bx < 2U; bx++) {
                uint8_t b = msk[row * 2U + bx];
                for (uint8_t bit = 0; bit < 8U; bit++) {
                    if (b & (1U << bit)) {
                        *dst++ = fg_hi;
                        *dst++ = fg_lo;
                    } else {
                        *dst++ = bg_hi;
                        *dst++ = bg_lo;
                    }
                }
            }
        }
    }

    lcd_set_window(x, y, x + total_w - 1U, y + 15U);
    lcd_write_burst(s_tile_buf, total_w * 16U * 2U);
}

void lcd_draw_angle_bar(uint16_t x, uint16_t y, uint16_t w, uint16_t h,
                        float actual_deg, float target_deg,
                        uint8_t enabled, uint16_t bar_col, uint16_t row_bg)
{
    if (w < 10U || h < 5U || h > 16U || x + w > LCD_W || y + h > LCD_H) return;

    /* 将 [-180°, +180°] 映射到进度条内部像素 [1 .. w-2] */
    const int16_t inner_w = (int16_t)w - 2;
    const int16_t mid_x   = 1 + inner_w / 2;

    float a_clamped = actual_deg;
    if (a_clamped >  180.0f) a_clamped =  180.0f;
    if (a_clamped < -180.0f) a_clamped = -180.0f;

    float t_clamped = target_deg;
    if (t_clamped >  180.0f) t_clamped =  180.0f;
    if (t_clamped < -180.0f) t_clamped = -180.0f;

    int16_t act_px = mid_x + (int16_t)((a_clamped / 180.0f) * (float)(inner_w / 2));
    int16_t tgt_px = mid_x + (int16_t)((t_clamped / 180.0f) * (float)(inner_w / 2));
    if (act_px < 1) act_px = 1;
    if (act_px > (int16_t)w - 2) act_px = (int16_t)w - 2;
    if (tgt_px < 1) tgt_px = 1;
    if (tgt_px > (int16_t)w - 2) tgt_px = (int16_t)w - 2;

    const int16_t fill_lo = (act_px < mid_x) ? act_px : mid_x;
    const int16_t fill_hi = (act_px > mid_x) ? act_px : mid_x;
    const uint16_t active_col = enabled ? bar_col : LCD_COL_DIM;
    const uint16_t track_bg   = 0x0821U;

    for (uint16_t r = 0; r < h; r++) {
        uint8_t *dst = &s_tile_buf[r * w * 2U];
        for (uint16_t c = 0; c < w; c++) {
            uint16_t col = track_bg;
            /* 圆角外框处理 */
            if ((r == 0U || r == h - 1U) && (c == 0U || c == w - 1U)) {
                col = row_bg;
            } else if (r == 0U || r == h - 1U || c == 0U || c == w - 1U) {
                col = LCD_COL_BORDER;
            } else {
                if ((int16_t)c >= fill_lo && (int16_t)c <= fill_hi) {
                    col = active_col;
                }
                if ((int16_t)c == mid_x) {
                    col = 0x5AEB; /* 0° 中心刻度线 */
                }
                if (enabled && (int16_t)c == tgt_px) {
                    col = LCD_COL_WHITE; /* 白色目标位置游标 */
                }
            }
            *dst++ = (uint8_t)(col >> 8);
            *dst++ = (uint8_t)(col & 0xFFU);
        }
    }

    lcd_set_window(x, y, x + w - 1U, y + h - 1U);
    lcd_write_burst(s_tile_buf, w * h * 2U);
}

void lcd_draw_scope_col(uint16_t x, uint16_t y, uint16_t h,
                        int16_t y_tgt, int16_t y_act, int16_t y_tor,
                        uint8_t is_cursor)
{
    if (x >= LCD_W || y + h > LCD_H || h == 0U || h > 200U) return;

    const uint16_t mid_r = h / 2U;
    const uint16_t qtr_r = h / 4U;

    for (uint16_t r = 0U; r < h; r++) {
        uint16_t col = is_cursor ? 0x298BU : LCD_COL_CARD;
        if (!is_cursor) {
            if (r == mid_r) {
                col = 0x39E7U; /* 0 基准线 */
            } else if ((r == qtr_r || r == mid_r + qtr_r) && ((x & 3U) == 0U)) {
                col = 0x2124U; /* 虚线刻度网格 */
            }
            if ((int16_t)r >= y_tor - 1 && (int16_t)r <= y_tor) {
                col = LCD_COL_AMBER;
            }
            if ((int16_t)r >= y_tgt - 1 && (int16_t)r <= y_tgt) {
                col = LCD_COL_BLUE;
            }
            if ((int16_t)r >= y_act - 1 && (int16_t)r <= y_act + 1) {
                col = LCD_COL_GREEN;
            }
        }
        s_tile_buf[r * 2U]      = (uint8_t)(col >> 8);
        s_tile_buf[r * 2U + 1U] = (uint8_t)(col & 0xFFU);
    }

    lcd_set_window(x, y, x, y + h - 1U);
    lcd_write_burst(s_tile_buf, h * 2U);
}

void lcd_st7789_init(void)
{
    LCD_BLK_OFF();
    LCD_CS_HIGH();
    LCD_DC_DATA();

    /* 硬件复位脉冲 */
    LCD_RES_LOW();
    HAL_Delay(30);
    LCD_RES_HIGH();
    HAL_Delay(60);

    lcd_write_cmd(0x11U); /* Sleep Out */
    HAL_Delay(120);

    lcd_write_cmd(0x36U); /* Memory Data Access Control: 横屏 280x240 */
    lcd_write_u8(0x70U);

    lcd_write_cmd(0x3AU); /* RGB565 16-bit 色彩格式 */
    lcd_write_u8(0x05U);

    lcd_write_cmd(0xB2U);
    lcd_write_u8(0x0CU);
    lcd_write_u8(0x0CU);
    lcd_write_u8(0x00U);
    lcd_write_u8(0x33U);
    lcd_write_u8(0x33U);

    lcd_write_cmd(0xB7U);
    lcd_write_u8(0x35U);

    lcd_write_cmd(0xBBU);
    lcd_write_u8(0x32U);

    lcd_write_cmd(0xC2U);
    lcd_write_u8(0x01U);

    lcd_write_cmd(0xC3U);
    lcd_write_u8(0x15U);

    lcd_write_cmd(0xC4U);
    lcd_write_u8(0x20U);

    lcd_write_cmd(0xC6U);
    lcd_write_u8(0x0FU); /* 60Hz 刷新率 */

    lcd_write_cmd(0xD0U);
    lcd_write_u8(0xA4U);
    lcd_write_u8(0xA1U);

    lcd_write_cmd(0xE0U);
    {
        static const uint8_t gamma_p[14] = {
            0xD0, 0x08, 0x0E, 0x09, 0x09, 0x05, 0x31,
            0x33, 0x48, 0x17, 0x14, 0x15, 0x31, 0x34
        };
        lcd_write_burst(gamma_p, 14U);
    }

    lcd_write_cmd(0xE1U);
    {
        static const uint8_t gamma_n[14] = {
            0xD0, 0x08, 0x0E, 0x09, 0x09, 0x15, 0x31,
            0x33, 0x48, 0x17, 0x14, 0x15, 0x31, 0x34
        };
        lcd_write_burst(gamma_n, 14U);
    }

    lcd_write_cmd(0x21U); /* IPS 反显开启 (色彩准确) */

    /* 先将显存全屏刷为深色背景再开启背光，杜绝上电闪白屏/花屏 */
    lcd_fill_rect(0U, 0U, LCD_W, LCD_H, LCD_COL_BG);

    lcd_write_cmd(0x29U); /* Display ON */
    HAL_Delay(10);
    LCD_BLK_ON();
}
