/**
  ******************************************************************************
  * @file    arm_ctrl_alg.h
  * @brief   7-DOF 机械臂高级控制算法模块 (V4 全功能版)：
  *          1. 事件驱动二阶运动学卡尔曼滤波器 (无反馈绝不漂移)
  *          2. 三维耦合重力模型前馈 + 动量扰动观测器 (PV-DOB) 复合零滞后抗重力保持
  *          3. 零力拖动示教模式 (Admittance Freedrive：手扶轻盈随动，松手半空即停，软限位弹性防撞)
  *          4. 7 轴同步五次 S 曲线支持 + 双模态防回弹静音阻尼 + 迟滞静摩擦防抖锁存
  ******************************************************************************
  */

#ifndef __ARM_CTRL_ALG_H__
#define __ARM_CTRL_ALG_H__

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ARM_ALG_NUM_JOINTS       7U

/* 控制算法功能开关位掩码 (对应协议 CMD_SET_CTRL_ALG = 0x16) */
#define ALG_FLAG_GRAVITY_COMP    (1U << 0)  /* 自适应重力保持补偿 */
#define ALG_FLAG_FEEDBACK_REG    (1U << 1)  /* 目标-实际位置闭环偏差修正 */
#define ALG_FLAG_KALMAN_FILTER   (1U << 2)  /* 卡尔曼状态估计与设定值平滑 */
#define ALG_FLAG_ANTI_REBOUND    (1U << 3)  /* 临界阻尼到位防回弹缓冲 */
#define ALG_FLAG_RNEA_3D_FF      (1U << 4)  /* 3D 耦合空间重力动力学零滞后前馈 (标定后生效) */
#define ALG_FLAG_SOFT_LIMIT      (1U << 5)  /* 关节软限位保护与弹性缓冲墙 */
#define ALG_FLAG_FREEDRIVE       (1U << 6)  /* 零力拖动示教模式 (导纳悬浮随动) */

#define ALG_FLAGS_DEFAULT        (ALG_FLAG_GRAVITY_COMP | ALG_FLAG_FEEDBACK_REG | \
                                  ALG_FLAG_KALMAN_FILTER | ALG_FLAG_ANTI_REBOUND | \
                                  ALG_FLAG_RNEA_3D_FF | ALG_FLAG_SOFT_LIMIT)

typedef struct {
    float x_pos;              /* 卡尔曼最优估计位置 (rad) */
    float x_vel;              /* 卡尔曼最优估计角速度 (rad/s) */
    float P00;
    float P01;
    float P11;
    float x_tor;              /* 卡尔曼滤波后实测力矩 (Nm) */
    float P_tor;
    uint32_t ticks_since_fb;  /* 距离上一帧真实 CAN 反馈经过的 2ms 周期数 */
    uint8_t initialized;
} arm_kalman_t;

typedef struct {
    arm_kalman_t kf;
    float smooth_target_rad;
    float smooth_target_vel;
    float err_lpf_rad;
    float dob_z;                 /* 动量扰动观测器内部辅助状态 (rad) */
    float grav_hold_rad;         /* 复合抗重力等效预偏置角 (rad) */
    float pos_trim_i_rad;        /* 相位超前阻尼静差精修积分角 (rad) */
    float pos_corr_rad;          /* 总合成安全位置补偿量 (rad) */
    float free_anchor_rad;       /* 零力拖动导纳悬浮锚点角 (rad) */
    float p_cmd_latched;         /* 下发位置指令缓存 (rad) */
    float v_cmd_prev;            /* 上一拍下发速度前馈指令 (rad/s) */
    float enable_ramp;
    float settle_blend;
    float kd_eff;
    uint8_t hold_locked;
    uint8_t was_freedrive;
} arm_joint_alg_t;

typedef struct {
    uint8_t flags;               /* 功能启用位掩码 ALG_FLAG_* */
    float grav_scale;            /* 重力保持补偿强度系数 (默认 1.0, 范围 0.0 ~ 2.5) */
    float fb_ki;                 /* 位置偏差闭环修正强度 (默认 1.6, 范围 0.0 ~ 5.0) */
    float kf_r_scale;            /* 卡尔曼观测噪声平滑倍率 (默认 1.0, 范围 0.2 ~ 5.0) */
    float anti_rebound_gain;     /* 到位防回弹阻尼增强倍率 (默认 1.65, 范围 1.0 ~ 3.0) */
    float shoulder_boost;        /* 肩部双电机(J1/J2)力矩与刚度放宽倍率 (默认 1.25, 范围 0.5 ~ 3.0) */
} arm_alg_params_t;

void arm_alg_init_all(arm_joint_alg_t states[ARM_ALG_NUM_JOINTS], arm_alg_params_t *params);

void arm_alg_reset_joint(arm_joint_alg_t *st, float init_pos_rad, float init_vel_rads, float init_tor_nm);

void arm_alg_kf_tick_2ms(arm_joint_alg_t *st);

void arm_alg_kf_update_on_can(arm_joint_alg_t *st,
                              float raw_pos_rad,
                              float raw_vel_rads,
                              float raw_tor_nm,
                              const arm_alg_params_t *params);

void arm_alg_step_joint(uint32_t idx,
                        arm_joint_alg_t *st,
                        const arm_alg_params_t *params,
                        uint8_t sync_traj_active,
                        uint8_t dyn_calibrated,
                        float model_grav_nm,
                        float soft_min_rad,
                        float soft_max_rad,
                        float *io_target_rad,
                        float *ref_pos_rad,
                        float *ref_vel_rads,
                        float ref_acc_rads2,
                        float kp_base,
                        float kd_base,
                        float max_vel,
                        float max_acc,
                        float pmax,
                        float vmax,
                        float dt,
                        float *out_p_cmd,
                        float *out_v_cmd,
                        float *out_kp_cmd,
                        float *out_kd_cmd,
                        float *out_tor_ff);

#ifdef __cplusplus
}
#endif

#endif /* __ARM_CTRL_ALG_H__ */
