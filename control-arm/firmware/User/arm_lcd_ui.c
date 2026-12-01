/**
  ******************************************************************************
  * @file    arm_lcd_ui.c
  * @brief   7-DOF 机械臂板载 LCD 三页实时监控与板载波形示波器实现
  ******************************************************************************
  */

#include "arm_lcd_ui.h"
#include "lcd_st7789.h"
#include "lcd_font_ascii.h"
#include <math.h>
#include <string.h>

static const uint16_t k_joint_colors[ARM_ALG_NUM_JOINTS] = {
    LCD_COL_BLUE, LCD_COL_GREEN, LCD_COL_AMBER, LCD_COL_PINK,
    LCD_COL_PURPLE, LCD_COL_CYAN, LCD_COL_ORANGE
};

static uint8_t  s_page = 0U;              /* 0: 7轴监控, 1: 参数标定诊断, 2: 板载实时示波器 */
static uint8_t  s_need_full_redraw = 1U;
static uint8_t  s_row_cursor = 0U;
static uint32_t s_last_ui_ms = 0U;
static uint32_t s_last_rate_ms = 0U;
static uint32_t s_prev_can_rx = 0U;
static uint32_t s_can_rx_hz = 0U;
static uint32_t s_estop_banner_until_ms = 0U;
static uint16_t s_scope_x = 0U;           /* 板载示波器水平扫描游标 (0..255) */

static uint8_t  s_key_down = 0U;
static uint8_t  s_key_long_fired = 0U;
static uint32_t s_key_press_ms = 0U;
static uint32_t s_last_key_scan_ms = 0U;

/* ======================== 零分配轻量格式化工具 ======================== */

static uint8_t u32_to_dec(char *tmp_rev, uint32_t v)
{
    uint8_t n = 0U;
    if (v == 0U) {
        tmp_rev[n++] = '0';
        return n;
    }
    while (v > 0U && n < 12U) {
        tmp_rev[n++] = (char)('0' + (v % 10U));
        v /= 10U;
    }
    return n;
}

static void put_u32_rjust(char *dst, uint8_t width, uint32_t v)
{
    char rev[12];
    uint8_t n = u32_to_dec(rev, v);
    for (uint8_t i = 0U; i < width; i++) dst[i] = ' ';
    uint8_t pos = width;
    for (uint8_t i = 0U; i < n && pos > 0U; i++) {
        dst[--pos] = rev[i];
    }
}

static void put_u32_ljust(char *dst, uint8_t width, uint32_t v)
{
    char rev[12];
    uint8_t n = u32_to_dec(rev, v);
    for (uint8_t i = 0U; i < width; i++) dst[i] = ' ';
    for (uint8_t i = 0U; i < n && i < width; i++) {
        dst[i] = rev[n - 1U - i];
    }
}

static void fmt_signed_1dec(char *out, float val, uint8_t width)
{
    for (uint8_t i = 0U; i < width; i++) out[i] = ' ';
    out[width] = '\0';

    if (!isfinite(val)) {
        if (width >= 3U) {
            out[width - 1U] = '-';
            out[width - 2U] = '-';
            out[width - 3U] = '-';
        }
        return;
    }
    if (val >  999.9f) val =  999.9f;
    if (val < -999.9f) val = -999.9f;

    int32_t v10 = (int32_t)lroundf(val * 10.0f);
    char sign = (v10 >= 0) ? '+' : '-';
    uint32_t mag = (uint32_t)((v10 >= 0) ? v10 : -v10);
    uint32_t ip  = mag / 10U;
    uint32_t fp  = mag % 10U;

    char rev[12];
    uint8_t n = u32_to_dec(rev, ip);

    int16_t p = (int16_t)width - 1;
    if (p >= 0) out[p--] = (char)('0' + fp);
    if (p >= 0) out[p--] = '.';
    for (uint8_t i = 0U; i < n && p >= 0; i++) {
        out[p--] = rev[i];
    }
    if (p >= 0) out[p] = sign;
}

static void put_u2dec_5(char *dst, float val)
{
    if (!isfinite(val) || val < 0.0f) val = 0.0f;
    if (val > 99.99f) val = 99.99f;

    uint32_t v100 = (uint32_t)lroundf(val * 100.0f);
    uint32_t ip = v100 / 100U;
    uint32_t fp = v100 % 100U;

    for (uint8_t i = 0U; i < 5U; i++) dst[i] = ' ';
    uint8_t idx = 0U;
    if (ip >= 10U) dst[idx++] = (char)('0' + (ip / 10U));
    dst[idx++] = (char)('0' + (ip % 10U));
    dst[idx++] = '.';
    dst[idx++] = (char)('0' + (fp / 10U));
    if (idx < 5U) dst[idx++] = (char)('0' + (fp % 10U));
}

/* ======================== 界面绘制逻辑 ======================== */

static void draw_static_chrome(uint8_t page)
{
    lcd_fill_rect(0U, 0U, LCD_W, LCD_H, LCD_COL_BG);

    lcd_fill_rect(0U, 0U, LCD_W, 24U, LCD_COL_HEADER);
    lcd_draw_hline(0U, 24U, LCD_W, LCD_COL_BORDER);

    lcd_fill_rect(0U, 217U, LCD_W, 23U, LCD_COL_HEADER);
    lcd_draw_hline(0U, 216U, LCD_W, LCD_COL_BORDER);

    if (page == 0U) {
        lcd_draw_str16(14U, 4U, "7", LCD_COL_CYAN, LCD_COL_HEADER);
        static const uint8_t title_p1[6] = { CN_ZHOU, CN_JI, CN_XIE, CN_BI, CN_JIAN, CN_KONG };
        lcd_draw_cn16_seq(22U, 4U, title_p1, 6U, LCD_COL_WHITE, LCD_COL_HEADER);

        lcd_draw_str12(6U,   26U, "J#",       LCD_COL_DIM, LCD_COL_BG);
        lcd_draw_str12(26U,  26U, "ST",       LCD_COL_DIM, LCD_COL_BG);
        lcd_draw_str12(56U,  26U, "POS(deg)", LCD_COL_DIM, LCD_COL_BG);
        lcd_draw_str12(112U, 26U, "ERR",      LCD_COL_DIM, LCD_COL_BG);
        lcd_draw_str12(152U, 26U, "TOR(Nm)",  LCD_COL_DIM, LCD_COL_BG);
        lcd_draw_str12(198U, 26U, "TMP",      LCD_COL_DIM, LCD_COL_BG);
        lcd_draw_str12(232U, 26U, "ANGLE",    LCD_COL_DIM, LCD_COL_BG);
        lcd_draw_hline(4U, 39U, LCD_W - 8U, LCD_COL_BORDER);

        for (uint8_t i = 0U; i < ARM_ALG_NUM_JOINTS; i++) {
            uint16_t ry  = (uint16_t)(40U + i * 25U);
            uint16_t rbg = (i & 1U) ? LCD_COL_ROW_ALT : LCD_COL_BG;
            if (rbg != LCD_COL_BG) {
                lcd_fill_rect(2U, ry, LCD_W - 4U, 24U, rbg);
            }
            char jname[3] = { 'J', (char)('1' + i), '\0' };
            lcd_draw_str16(5U, ry + 4U, jname, k_joint_colors[i], rbg);
        }
    } else if (page == 1U) {
        lcd_draw_str16(14U, 4U, "7", LCD_COL_AMBER, LCD_COL_HEADER);
        static const uint8_t title_p2[5] = { CN_ZHOU, CN_KONG, CN_JIAN, CN_ZHEN, CN_DUAN };
        lcd_draw_cn16_seq(22U, 4U, title_p2, 5U, LCD_COL_WHITE, LCD_COL_HEADER);

        lcd_fill_rect(8U, 30U, 264U, 90U, LCD_COL_CARD);
        lcd_draw_rect_outline(8U, 30U, 264U, 90U, LCD_COL_BORDER);
        lcd_draw_str12(16U, 35U, "[3D-DYN & SHOULDER COMPLIANCE]", LCD_COL_CYAN, LCD_COL_CARD);

        lcd_fill_rect(8U, 125U, 264U, 87U, LCD_COL_CARD);
        lcd_draw_rect_outline(8U, 125U, 264U, 87U, LCD_COL_BORDER);
        lcd_draw_str12(16U, 130U, "[DUAL-FDCAN & THERMAL HEALTH]", LCD_COL_AMBER, LCD_COL_CARD);
        lcd_draw_str12(16U, 196U, "KEY(PA15): Click=Page  Hold=E-STOP", LCD_COL_DIM, LCD_COL_CARD);
    } else {
        /* 第 3 页：板载实时三通道波形示波器 */
        lcd_draw_str16(14U, 4U, "SCOPE ", LCD_COL_GREEN, LCD_COL_HEADER);
        lcd_draw_str12(64U, 6U, "J2:TGT/ACT/TOR", LCD_COL_WHITE, LCD_COL_HEADER);

        lcd_fill_rect(10U, 30U, 260U, 152U, LCD_COL_CARD);
        lcd_draw_rect_outline(10U, 30U, 260U, 152U, LCD_COL_BORDER);
        lcd_draw_str12(14U, 188U, "BLU:Target  GRN:Actual  AMB:Torque", LCD_COL_DIM, LCD_COL_BG);
        s_scope_x = 0U;
    }
}

static void draw_header_and_footer(uint32_t now_ms, const arm_lcd_snapshot_t *snap)
{
    if (now_ms < s_estop_banner_until_ms) {
        static const uint8_t estop_cn[2] = { CN_JI_STOP, CN_TING };
        lcd_draw_str12(124U, 6U, " [!", LCD_COL_RED, LCD_COL_HEADER);
        lcd_draw_cn16_seq(142U, 4U, estop_cn, 2U, LCD_COL_RED, LCD_COL_HEADER);
        lcd_draw_str12(174U, 6U, " DIS!]    ", LCD_COL_RED, LCD_COL_HEADER);
    } else if (snap->alg.flags & ALG_FLAG_FREEDRIVE) {
        lcd_draw_str12(126U, 6U, "[FREEDRIVE TEACH]  ", LCD_COL_GREEN, LCD_COL_DARK_GREEN);
    } else {
        uint8_t en_cnt = 0U;
        uint8_t on_cnt = 0U;
        for (uint8_t i = 0U; i < ARM_ALG_NUM_JOINTS; i++) {
            if (snap->state[i] == 1U) en_cnt++;
            if (snap->can_online[i]) on_cnt++;
        }

        char en_buf[7] = { 'E', 'N', ':', (char)('0' + en_cnt), '/', '7', '\0' };
        lcd_draw_str12(126U, 6U, en_buf, (en_cnt > 0U) ? LCD_COL_GREEN : LCD_COL_DIM, LCD_COL_HEADER);

        if (snap->sync_moving) {
            lcd_draw_str12(168U, 6U, "SYNC! ", LCD_COL_AMBER, LCD_COL_HEADER);
        } else {
            lcd_draw_str12(168U, 6U, snap->pc_linked ? "PC:ON " : "PC:-- ",
                           snap->pc_linked ? LCD_COL_GREEN : LCD_COL_DIM, LCD_COL_HEADER);
        }

        char can_buf[8] = { 'C', 'A', 'N', ':', (char)('0' + on_cnt), '/', '7', '\0' };
        lcd_draw_str12(210U, 6U, can_buf,
                       (on_cnt == 7U) ? LCD_COL_GREEN : ((on_cnt > 0U) ? LCD_COL_AMBER : LCD_COL_RED),
                       LCD_COL_HEADER);
    }

    const uint8_t flg = snap->alg.flags;
    char foot[] = "G:Y 3D:- L:Y K:Y SH:1.25 P1/3";
    foot[2]  = (flg & ALG_FLAG_GRAVITY_COMP) ? 'Y' : '-';
    foot[7]  = ((flg & ALG_FLAG_RNEA_3D_FF) && snap->dyn_calibrated) ? 'Y' : '-';
    foot[11] = (flg & ALG_FLAG_SOFT_LIMIT)   ? 'Y' : '-';
    foot[15] = (flg & ALG_FLAG_KALMAN_FILTER)? 'Y' : '-';
    {
        char sh5[5];
        put_u2dec_5(sh5, snap->alg.shoulder_boost);
        memcpy(&foot[20], sh5, 4U);
    }
    foot[26] = (char)('1' + s_page);
    lcd_draw_str12(18U, 223U, foot, LCD_COL_CYAN, LCD_COL_HEADER);
}

static void draw_joint_row(uint8_t idx, const arm_lcd_snapshot_t *snap)
{
    const uint16_t ry  = (uint16_t)(40U + idx * 25U);
    const uint16_t rbg = (idx & 1U) ? LCD_COL_ROW_ALT : LCD_COL_BG;
    const uint8_t  st  = snap->state[idx];
    const uint8_t  en  = (st == 1U) ? 1U : 0U;

    if (st == 1U) {
        if (snap->alg.flags & ALG_FLAG_FREEDRIVE) {
            lcd_draw_str12(25U, ry + 6U, "FD ", LCD_COL_CYAN, LCD_COL_DARK_GREEN);
        } else {
            lcd_draw_str12(25U, ry + 6U, " ON", LCD_COL_GREEN, LCD_COL_DARK_GREEN);
        }
    } else if (st > 1U) {
        lcd_draw_str12(25U, ry + 6U, "ERR", LCD_COL_WHITE, LCD_COL_RED);
    } else if (!snap->can_online[idx]) {
        lcd_draw_str12(25U, ry + 6U, "OFF", LCD_COL_DIM, rbg);
    } else {
        lcd_draw_str12(25U, ry + 6U, " --", LCD_COL_DIM, rbg);
    }

    char pos_buf[8];
    if (snap->can_online[idx]) {
        fmt_signed_1dec(pos_buf, snap->actual_deg[idx], 7U);
    } else {
        memcpy(pos_buf, "  ---.-", 8U);
    }
    lcd_draw_str16(48U, ry + 4U, pos_buf, en ? LCD_COL_WHITE : LCD_COL_DIM, rbg);

    char err_buf[7];
    uint16_t err_col = LCD_COL_DIM;
    if (en) {
        float err = snap->target_deg[idx] - snap->actual_deg[idx];
        float ae  = fabsf(err);
        fmt_signed_1dec(err_buf, err, 6U);
        err_col = (ae < 0.5f) ? LCD_COL_GREEN : ((ae < 3.0f) ? LCD_COL_AMBER : LCD_COL_RED);
    } else {
        memcpy(err_buf, "   ---", 7U);
    }
    lcd_draw_str12(108U, ry + 6U, err_buf, err_col, rbg);

    char tor_buf[8];
    if (snap->can_online[idx]) {
        fmt_signed_1dec(tor_buf, snap->actual_tor[idx], 6U);
        tor_buf[6] = 'N';
        tor_buf[7] = '\0';
    } else {
        memcpy(tor_buf, "  ---N ", 8U);
    }
    lcd_draw_str12(148U, ry + 6U, tor_buf, en ? LCD_COL_CYAN : LCD_COL_DIM, rbg);

    float max_t = (snap->temp_mos[idx] > snap->temp_coil[idx]) ? snap->temp_mos[idx] : snap->temp_coil[idx];
    char tmp_buf[6] = " --C ";
    uint16_t tmp_col = LCD_COL_WHITE;
    if (snap->can_online[idx] && max_t > 0.5f && max_t < 150.0f) {
        uint32_t ti = (uint32_t)lroundf(max_t);
        put_u32_rjust(tmp_buf, 3U, ti);
        tmp_buf[3] = 'C';
        tmp_buf[4] = ' ';
        tmp_buf[5] = '\0';
        if (max_t >= 70.0f) tmp_col = LCD_COL_RED;
        else if (max_t >= 50.0f) tmp_col = LCD_COL_AMBER;
    } else {
        tmp_col = LCD_COL_DIM;
    }
    lcd_draw_str12(194U, ry + 6U, tmp_buf, tmp_col, rbg);

    lcd_draw_angle_bar(228U, ry + 7U, 46U, 10U,
                       snap->actual_deg[idx], snap->target_deg[idx],
                       en, k_joint_colors[idx], rbg);
}

static void draw_diag_page(const arm_lcd_snapshot_t *snap)
{
    {
        char line[] = "Base Kp:     Kd:     Vel:      ";
        put_u2dec_5(&line[8],  snap->kp_base);
        put_u2dec_5(&line[16], snap->kd_base);
        put_u2dec_5(&line[25], snap->max_vel);
        lcd_draw_str12(16U, 52U, line, LCD_COL_WHITE, LCD_COL_CARD);
    }
    {
        char line[] = "ShBoost:    x  J1:      J2:     ";
        const float j1_kp = snap->kp_base * 5.50f * snap->alg.shoulder_boost;
        const float j2_kp = snap->kp_base * 5.50f * snap->alg.shoulder_boost;
        char sh5[5];
        put_u2dec_5(sh5, snap->alg.shoulder_boost);
        memcpy(&line[8], sh5, 4U);
        put_u2dec_5(&line[18], j1_kp);
        put_u2dec_5(&line[27], j2_kp);
        lcd_draw_str12(16U, 69U, line, LCD_COL_GREEN, LCD_COL_CARD);
    }
    {
        lcd_draw_str12(16U, 86U,
                       snap->dyn_calibrated ? "3D RNEA Calib: [SAVED IN FLASH] "
                                            : "3D RNEA Calib: [UNCALIB -> DOB] ",
                       snap->dyn_calibrated ? LCD_COL_GREEN : LCD_COL_AMBER, LCD_COL_CARD);
    }
    {
        lcd_draw_str12(16U, 103U,
                       (snap->alg.flags & ALG_FLAG_FREEDRIVE)
                       ? "Mode: ZERO-G FREEDRIVE TEACH    "
                       : "Mode: 7-AXIS SYNC S-CURVE HOLD  ",
                       LCD_COL_CYAN, LCD_COL_CARD);
    }
    {
        char line[] = "CAN RX:          Rate:     Hz  ";
        put_u32_ljust(&line[7],  9U, snap->can_rx_count);
        put_u32_rjust(&line[22], 4U, s_can_rx_hz);
        lcd_draw_str12(16U, 146U, line, LCD_COL_GREEN, LCD_COL_CARD);
    }
    {
        char line[] = "CAN1[J2:- J5:- J6:- J7:-]      ";
        line[8]  = snap->can_online[1] ? 'O' : '-';
        line[13] = snap->can_online[4] ? 'O' : '-';
        line[18] = snap->can_online[5] ? 'O' : '-';
        line[23] = snap->can_online[6] ? 'O' : '-';
        lcd_draw_str12(16U, 162U, line, LCD_COL_WHITE, LCD_COL_CARD);
    }
    {
        float peak_t = 0.0f;
        uint8_t hot_j = 1U;
        for (uint8_t i = 0U; i < ARM_ALG_NUM_JOINTS; i++) {
            float t = (snap->temp_mos[i] > snap->temp_coil[i]) ? snap->temp_mos[i] : snap->temp_coil[i];
            if (t > peak_t && t < 150.0f) {
                peak_t = t;
                hot_j = (uint8_t)(i + 1U);
            }
        }
        char line[] = "CAN2[J1:- J3:- J4:-] Max:   C J1";
        line[8]  = snap->can_online[0] ? 'O' : '-';
        line[13] = snap->can_online[2] ? 'O' : '-';
        line[18] = snap->can_online[3] ? 'O' : '-';
        put_u32_rjust(&line[25], 3U, (uint32_t)lroundf(peak_t));
        line[31] = (char)('0' + hot_j);
        lcd_draw_str12(16U, 178U, line, (peak_t >= 60.0f) ? LCD_COL_AMBER : LCD_COL_WHITE, LCD_COL_CARD);
    }
}

static void draw_scope_step(const arm_lcd_snapshot_t *snap)
{
    /* 绘制 J2 肩俯仰实时波形: [-120°, +120°] -> [149, 1], 力矩 [-8Nm, +8Nm] -> [149, 1] */
    const uint16_t h = 150U;
    const float half_h = 74.0f;

    float tgt = snap->target_deg[1];
    float act = snap->actual_deg[1];
    float tor = snap->actual_tor[1];
    if (tgt >  120.0f) tgt =  120.0f;
    if (tgt < -120.0f) tgt = -120.0f;
    if (act >  120.0f) act =  120.0f;
    if (act < -120.0f) act = -120.0f;
    if (tor >    8.0f) tor =    8.0f;
    if (tor <   -8.0f) tor =   -8.0f;

    int16_t y_tgt = (int16_t)(75.0f - (tgt / 120.0f) * half_h);
    int16_t y_act = (int16_t)(75.0f - (act / 120.0f) * half_h);
    int16_t y_tor = (int16_t)(75.0f - (tor /   8.0f) * half_h);

    lcd_draw_scope_col((uint16_t)(11U + s_scope_x), 31U, h, y_tgt, y_act, y_tor, 0U);
    uint16_t next_x = (uint16_t)((s_scope_x + 1U) % 258U);
    lcd_draw_scope_col((uint16_t)(11U + next_x), 31U, h, 0, 0, 0, 1U);
    s_scope_x = next_x;

    char val_line[] = "J2 Tgt:       Act:       Tor:      N";
    fmt_signed_1dec(&val_line[7],  snap->target_deg[1], 6U);
    val_line[13] = ' ';
    fmt_signed_1dec(&val_line[18], snap->actual_deg[1], 6U);
    val_line[24] = ' ';
    fmt_signed_1dec(&val_line[29], snap->actual_tor[1], 6U);
    val_line[35] = 'N';
    lcd_draw_str12(14U, 202U, val_line, LCD_COL_WHITE, LCD_COL_BG);
}

void arm_lcd_ui_init(void)
{
    lcd_st7789_init();
    s_page = 0U;
    s_need_full_redraw = 1U;
    s_row_cursor = 0U;
    draw_static_chrome(s_page);
    s_need_full_redraw = 0U;
}

uint8_t arm_lcd_ui_tick(uint32_t now_ms, const arm_lcd_snapshot_t *snap)
{
    uint8_t action = ARM_LCD_ACT_NONE;
    if (snap == NULL) return action;

    if (now_ms - s_last_key_scan_ms >= 10U) {
        s_last_key_scan_ms = now_ms;
        const uint8_t pressed = (HAL_GPIO_ReadPin(USER_KEY_GPIO_Port, USER_KEY_Pin) == GPIO_PIN_RESET) ? 1U : 0U;

        if (pressed && !s_key_down) {
            s_key_down = 1U;
            s_key_long_fired = 0U;
            s_key_press_ms = now_ms;
        } else if (pressed && s_key_down) {
            if (!s_key_long_fired && (now_ms - s_key_press_ms >= 900U)) {
                s_key_long_fired = 1U;
                s_estop_banner_until_ms = now_ms + 2500U;
                action = ARM_LCD_ACT_ESTOP;
            }
        } else if (!pressed && s_key_down) {
            if (!s_key_long_fired && (now_ms - s_key_press_ms >= 30U)) {
                s_page = (uint8_t)((s_page + 1U) % 3U);
                s_need_full_redraw = 1U;
            }
            s_key_down = 0U;
        }
    }

    if (now_ms - s_last_rate_ms >= 500U) {
        uint32_t dt_ms = now_ms - s_last_rate_ms;
        uint32_t diff  = snap->can_rx_count - s_prev_can_rx;
        s_can_rx_hz    = (dt_ms > 0U) ? ((diff * 1000U) / dt_ms) : 0U;
        s_prev_can_rx  = snap->can_rx_count;
        s_last_rate_ms = now_ms;
    }

    if (s_need_full_redraw) {
        draw_static_chrome(s_page);
        s_need_full_redraw = 0U;
        s_row_cursor = 0U;
    }

    if (now_ms - s_last_ui_ms >= 25U) {
        s_last_ui_ms = now_ms;

        if (s_page == 0U) {
            if (s_row_cursor == 0U) {
                draw_header_and_footer(now_ms, snap);
            }
            for (uint8_t k = 0U; k < 2U; k++) {
                if (s_row_cursor < ARM_ALG_NUM_JOINTS) {
                    draw_joint_row(s_row_cursor, snap);
                    s_row_cursor++;
                }
            }
            if (s_row_cursor >= ARM_ALG_NUM_JOINTS) {
                s_row_cursor = 0U;
            }
        } else if (s_page == 1U) {
            draw_header_and_footer(now_ms, snap);
            draw_diag_page(snap);
        } else {
            if ((s_scope_x & 7U) == 0U) {
                draw_header_and_footer(now_ms, snap);
            }
            draw_scope_step(snap);
        }
    }

    return action;
}
