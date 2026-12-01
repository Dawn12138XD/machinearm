/**
  ******************************************************************************
  * @file    arm_lcd_ui.h
  * @brief   7-DOF 机械臂板载 LCD 三页实时状态监控与实时波形示波器模块
  *          - 第 1 页：7 轴实时监控表 (状态/KF角度/误差/力矩/温度/双向角度条)
  *          - 第 2 页：控制参数、3D 动力学标定状态与双路 CAN 诊断
  *          - 第 3 页：板载实时三通道波形示波器 (目标角/实测角/输出力矩扫描曲线)
  *          - 板载按键 PA15：短按循环切页 (P1->P2->P3)，长按 0.9s 硬件急停全失能
  ******************************************************************************
  */

#ifndef __ARM_LCD_UI_H__
#define __ARM_LCD_UI_H__

#include <stdint.h>
#include "arm_ctrl_alg.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ARM_LCD_ACT_NONE   0U
#define ARM_LCD_ACT_ESTOP  1U

typedef struct {
    uint8_t  state[ARM_ALG_NUM_JOINTS];
    uint8_t  enabled[ARM_ALG_NUM_JOINTS];
    uint8_t  can_online[ARM_ALG_NUM_JOINTS];
    float    actual_deg[ARM_ALG_NUM_JOINTS];
    float    target_deg[ARM_ALG_NUM_JOINTS];
    float    actual_tor[ARM_ALG_NUM_JOINTS];
    float    temp_mos[ARM_ALG_NUM_JOINTS];
    float    temp_coil[ARM_ALG_NUM_JOINTS];
    float    kp_base;
    float    kd_base;
    float    max_vel;
    float    max_acc;
    uint32_t can_rx_count;
    uint32_t motor_tx_errors;
    uint8_t  pc_linked;
    uint8_t  dyn_calibrated;
    uint8_t  sync_moving;
    arm_alg_params_t alg;
} arm_lcd_snapshot_t;

void arm_lcd_ui_init(void);

uint8_t arm_lcd_ui_tick(uint32_t now_ms, const arm_lcd_snapshot_t *snap);

#ifdef __cplusplus
}
#endif

#endif /* __ARM_LCD_UI_H__ */
