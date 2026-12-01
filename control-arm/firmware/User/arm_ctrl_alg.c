/**
  ******************************************************************************
  * @file    arm_ctrl_alg.c
  * @brief   7-DOF 机械臂 V4 闭环控制实现：
  *          融合 3D 耦合重力动力学前馈、PV-DOB 动量扰动观测、7 轴同步五次 S 曲线、
  *          导纳悬浮零力拖动示教、软限位缓冲墙以及半空零回弹静稳锁存控制
  ******************************************************************************
  */

#include "arm_ctrl_alg.h"
#include "dm_motor_drv.h"
#include <math.h>
#include <string.h>

#define FB_LOCK_ENTER_RAD        0.0021f  /* ~0.12° 高精度到位静稳锁存靶心 */
#define FB_LOCK_EXIT_RAD         0.0045f  /* ~0.26° 退出锁存快速唤醒阈值 */
#define FB_SOFT_TAPER_RAD        0.0096f  /* ~0.55° 精修积分平滑过渡区 */
#define FB_FRESH_MAX_TICKS       20U      /* 反馈有效窗口: 20 * 2ms = 40ms */

/* 双臂台架水平侧装下，J1 与 J2 对称承担全臂悬臂重量；同时适度增强肘腕有效刚度以消除减速器摩擦死区 */
static const float k_joint_kp_scale[ARM_ALG_NUM_JOINTS] = {
    5.60f, 5.60f, 2.85f, 2.85f, 1.45f, 1.45f, 1.25f
};

static const float k_max_grav_hold_rad[ARM_ALG_NUM_JOINTS] = {
    0.68f, 0.68f, 0.44f, 0.44f, 0.28f, 0.28f, 0.24f
};

static const float k_max_total_corr_rad[ARM_ALG_NUM_JOINTS] = {
    0.92f, 0.92f, 0.58f, 0.58f, 0.38f, 0.38f, 0.34f
};

static const float k_max_cmd_gap_rad[ARM_ALG_NUM_JOINTS] = {
    1.15f, 1.15f, 0.72f, 0.72f, 0.50f, 0.50f, 0.45f
};

static const float k_max_traj_lead_rad[ARM_ALG_NUM_JOINTS] = {
    0.90f, 0.90f, 0.62f, 0.62f, 0.48f, 0.48f, 0.42f
};

static const float k_joint_eff_inertia[ARM_ALG_NUM_JOINTS] = {
    0.195f, 0.195f, 0.055f, 0.045f, 0.008f, 0.007f, 0.003f
};

static const float k_joint_damping_scale[ARM_ALG_NUM_JOINTS] = {
    1.80f, 1.80f, 1.20f, 1.20f, 0.85f, 0.85f, 0.75f
};

/* 零力拖动示教模式下的轻柔悬浮锚点刚度与阻尼：既能稳稳托住重力不坠落，又能两指轻松拨动 */
static const float k_freedrive_kp[ARM_ALG_NUM_JOINTS] = {
    9.50f, 9.50f, 4.20f, 4.20f, 1.60f, 1.60f, 1.10f
};
static const float k_freedrive_kd[ARM_ALG_NUM_JOINTS] = {
    0.65f, 0.65f, 0.32f, 0.32f, 0.14f, 0.14f, 0.10f
};
static const float k_freedrive_touch_rad[ARM_ALG_NUM_JOINTS] = {
    0.020f, 0.020f, 0.024f, 0.024f, 0.030f, 0.030f, 0.032f
};

static inline float alg_clampf(float v, float lo, float hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

void arm_alg_init_all(arm_joint_alg_t states[ARM_ALG_NUM_JOINTS], arm_alg_params_t *params)
{
    if (states != NULL) {
        memset(states, 0, sizeof(arm_joint_alg_t) * ARM_ALG_NUM_JOINTS);
        for (uint32_t i = 0U; i < ARM_ALG_NUM_JOINTS; i++) {
            arm_alg_reset_joint(&states[i], 0.0f, 0.0f, 0.0f);
            states[i].kf.initialized = 0U;
        }
    }
    if (params != NULL) {
        params->flags             = ALG_FLAGS_DEFAULT;
        params->grav_scale        = 1.0f;
        params->fb_ki             = 2.0f;
        params->kf_r_scale        = 1.0f;
        params->anti_rebound_gain = 1.65f;
        params->shoulder_boost    = 1.25f;
    }
}

void arm_alg_reset_joint(arm_joint_alg_t *st, float init_pos_rad, float init_vel_rads, float init_tor_nm)
{
    if (st == NULL) return;
    st->kf.x_pos          = init_pos_rad;
    st->kf.x_vel          = init_vel_rads;
    st->kf.P00            = 1.0e-4f;
    st->kf.P01            = 0.0f;
    st->kf.P11            = 1.0e-2f;
    st->kf.x_tor          = init_tor_nm;
    st->kf.P_tor          = 5.0e-2f;
    st->kf.ticks_since_fb = 0U;
    st->kf.initialized    = 1U;

    st->smooth_target_rad = init_pos_rad;
    st->smooth_target_vel = 0.0f;
    st->err_lpf_rad       = 0.0f;
    st->dob_z             = 0.0f;
    st->grav_hold_rad     = 0.0f;
    st->pos_trim_i_rad    = 0.0f;
    st->pos_corr_rad      = 0.0f;
    st->free_anchor_rad   = init_pos_rad;
    st->p_cmd_latched     = init_pos_rad;
    st->v_cmd_prev        = 0.0f;
    st->enable_ramp       = 0.0f;
    st->settle_blend      = 1.0f;
    st->kd_eff            = 0.8f;
    st->hold_locked       = 1U;
    st->was_freedrive     = 0U;
}

void arm_alg_kf_tick_2ms(arm_joint_alg_t *st)
{
    if (st == NULL || !st->kf.initialized) return;

    if (st->kf.ticks_since_fb < 10000U) {
        st->kf.ticks_since_fb++;
    }
    if (st->kf.ticks_since_fb > FB_FRESH_MAX_TICKS) {
        st->kf.x_vel = 0.0f;
    }
}

void arm_alg_kf_update_on_can(arm_joint_alg_t *st,
                              float raw_pos_rad,
                              float raw_vel_rads,
                              float raw_tor_nm,
                              const arm_alg_params_t *params)
{
    if (st == NULL || !isfinite(raw_pos_rad) || !isfinite(raw_vel_rads) || !isfinite(raw_tor_nm)) {
        return;
    }

    const uint32_t elapsed_ticks = (st->kf.ticks_since_fb > 0U) ? st->kf.ticks_since_fb : 1U;
    const float dt = alg_clampf((float)elapsed_ticks * 0.002f, 0.002f, 0.050f);
    st->kf.ticks_since_fb = 0U;

    if (!st->kf.initialized || fabsf(raw_pos_rad - st->kf.x_pos) > 1.2f) {
        st->kf.x_pos       = raw_pos_rad;
        st->kf.x_vel       = raw_vel_rads;
        st->kf.P00         = 1.0e-4f;
        st->kf.P01         = 0.0f;
        st->kf.P11         = 1.0e-2f;
        st->kf.x_tor       = raw_tor_nm;
        st->kf.P_tor       = 5.0e-2f;
        st->kf.initialized = 1U;
        return;
    }

    if (params != NULL && !(params->flags & ALG_FLAG_KALMAN_FILTER)) {
        st->kf.x_pos = raw_pos_rad;
        st->kf.x_vel = raw_vel_rads;
        st->kf.x_tor = raw_tor_nm;
        return;
    }

    st->kf.x_pos += st->kf.x_vel * dt;

    const float qa  = 12.0f;
    const float dt2 = dt * dt;
    const float dt3 = dt2 * dt;
    const float dt4 = dt2 * dt2;

    const float p00_pred = st->kf.P00 + dt * (2.0f * st->kf.P01 + dt * st->kf.P11) + 0.25f * qa * dt4;
    const float p01_pred = st->kf.P01 + dt * st->kf.P11 + 0.5f * qa * dt3;
    const float p11_pred = st->kf.P11 + qa * dt2;
    st->kf.P_tor += 0.015f;

    const float r_scale = (params != NULL) ? alg_clampf(params->kf_r_scale, 0.2f, 5.0f) : 1.0f;
    const float R_pos = 6.5e-6f * r_scale;
    const float R_vel = 9.0e-3f * r_scale;
    const float R_tor = 6.0e-2f * r_scale;

    {
        const float y_p  = raw_pos_rad - st->kf.x_pos;
        const float S_p  = p00_pred + R_pos;
        const float K_p0 = p00_pred / S_p;
        const float K_p1 = p01_pred / S_p;

        st->kf.x_pos += K_p0 * y_p;
        st->kf.x_vel += K_p1 * y_p;

        st->kf.P00 = (1.0f - K_p0) * p00_pred;
        st->kf.P01 = (1.0f - K_p0) * p01_pred;
        st->kf.P11 = p11_pred - K_p1 * p01_pred;
    }

    {
        const float y_v  = raw_vel_rads - st->kf.x_vel;
        const float S_v  = st->kf.P11 + R_vel;
        const float K_v0 = st->kf.P01 / S_v;
        const float K_v1 = st->kf.P11 / S_v;

        st->kf.x_pos += K_v0 * y_v;
        st->kf.x_vel += K_v1 * y_v;

        const float p01_old = st->kf.P01;
        st->kf.P00 = st->kf.P00 - K_v0 * p01_old;
        st->kf.P01 = (1.0f - K_v1) * p01_old;
        st->kf.P11 = (1.0f - K_v1) * st->kf.P11;
    }

    if (st->kf.P00 < 1.0e-9f) st->kf.P00 = 1.0e-9f;
    if (st->kf.P11 < 1.0e-7f) st->kf.P11 = 1.0e-7f;

    {
        const float K_t = st->kf.P_tor / (st->kf.P_tor + R_tor);
        st->kf.x_tor += K_t * (raw_tor_nm - st->kf.x_tor);
        st->kf.P_tor  = (1.0f - K_t) * st->kf.P_tor;
    }
}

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
                        float *out_tor_ff)
{
    if (idx >= ARM_ALG_NUM_JOINTS || st == NULL || params == NULL || io_target_rad == NULL) return;

    const uint8_t use_kf        = (params->flags & ALG_FLAG_KALMAN_FILTER) != 0U;
    const uint8_t use_grav      = (params->flags & ALG_FLAG_GRAVITY_COMP)  != 0U;
    const uint8_t use_fb        = (params->flags & ALG_FLAG_FEEDBACK_REG)  != 0U;
    const uint8_t use_ar        = (params->flags & ALG_FLAG_ANTI_REBOUND)  != 0U;
    const uint8_t use_3d_ff     = (params->flags & ALG_FLAG_RNEA_3D_FF)    != 0U && dyn_calibrated;
    const uint8_t use_soft_lim  = (params->flags & ALG_FLAG_SOFT_LIMIT)    != 0U;
    const uint8_t use_freedrive = (params->flags & ALG_FLAG_FREEDRIVE)     != 0U;
    const uint8_t fb_fresh      = (st->kf.initialized && st->kf.ticks_since_fb <= FB_FRESH_MAX_TICKS) ? 1U : 0U;

    if (st->enable_ramp < 1.0f) {
        st->enable_ramp = alg_clampf(st->enable_ramp + dt * 4.0f, 0.0f, 1.0f);
    }

    const float p_act = st->kf.x_pos;
    const float v_act = st->kf.x_vel;

    /* ---------------- 正常位置刚度计算 ---------------- */
    const float sh_boost = alg_clampf(params->shoulder_boost, 0.5f, 3.0f);
    float joint_kp_mult = k_joint_kp_scale[idx];
    if (idx <= 1U) {
        joint_kp_mult *= sh_boost;
    } else if (idx <= 3U) {
        joint_kp_mult *= (1.0f + 0.35f * (sh_boost - 1.0f));
    }
    const float kp_normal = alg_clampf(kp_base * joint_kp_mult, KP_MIN, KP_MAX);

    /* ======================== 分支 A：零力拖动示教模式 (Admittance Freedrive) ======================== */
    if (use_freedrive && fb_fresh) {
        const float kp_free = k_freedrive_kp[idx];
        const float kd_free = k_freedrive_kd[idx];
        const float max_gh  = 0.85f;

        if (!st->was_freedrive) {
            /* 刚切入零力拖动瞬间：将当前闭环托举力矩无缝等效力矩换算至轻柔弹簧锚点，确保切换瞬间零下坠！ */
            const float cur_hold_nm = kp_normal * (st->p_cmd_latched - p_act);
            st->free_anchor_rad = p_act;
            st->dob_z = alg_clampf(cur_hold_nm / kp_free, -max_gh, max_gh);
            st->was_freedrive = 1U;
        }

        /* 计算抗重力弹簧预偏置：若已完成 3D 极性标定，直接融合零滞后 3D 重力模型；否则保持自适应悬浮偏置 */
        float grav_free_rad = st->dob_z;
        if (use_3d_ff && use_grav) {
            const float g_scale = alg_clampf(params->grav_scale, 0.0f, 2.0f);
            const float d_3d = alg_clampf((model_grav_nm * g_scale) / kp_free, -max_gh, max_gh);
            /* 75% 实时 3D 姿态重力模型 + 25% 进入时自适应残差偏置 */
            grav_free_rad = alg_clampf(0.75f * d_3d + 0.25f * st->dob_z, -max_gh, max_gh);
        } else if (!use_grav) {
            grav_free_rad = 0.0f;
        }

        /* 导纳人手推拉检测：当外力使实测角偏离悬浮锚点超过轻触阈值 (~1.1°)，锚点丝滑跟随手部移动！ */
        const float e_push  = p_act - st->free_anchor_rad;
        const float touch_db = k_freedrive_touch_rad[idx];
        if (fabsf(e_push) > touch_db) {
            const float push_excess = (e_push > 0.0f) ? (e_push - touch_db) : (e_push + touch_db);
            /* 顺滑导纳滑移增益：推力越大跟手越快，松手瞬间锚点即刻驻停在空中！ */
            st->free_anchor_rad += 16.0f * push_excess * dt;

            /* 未标定 3D 模型时，随姿态大角度改变缓慢自适应修正重力悬浮量 */
            if (use_grav && !use_3d_ff && fabsf(v_act) < 0.35f) {
                st->dob_z = alg_clampf(st->dob_z - 0.35f * push_excess * dt, -max_gh, max_gh);
            }
        }

        /* 软限位弹性防撞墙：在拖动示教中把悬浮锚点严密限制在安全软限位内，推到边界自动产生柔和回弹感 */
        if (use_soft_lim && soft_min_rad < soft_max_rad) {
            const float lo = (p_act < soft_min_rad) ? (p_act - 0.02f) : soft_min_rad;
            const float hi = (p_act > soft_max_rad) ? (p_act + 0.02f) : soft_max_rad;
            st->free_anchor_rad = alg_clampf(st->free_anchor_rad, lo, hi);
        }

        /* 实时同步目标值与轨迹状态为当前实测角，确保随时记录示教关键帧或退出拖动时 100% 无冲击！ */
        *io_target_rad        = p_act;
        *ref_pos_rad          = p_act;
        *ref_vel_rads         = 0.0f;
        st->smooth_target_rad = p_act;
        st->smooth_target_vel = 0.0f;
        st->hold_locked       = 0U;
        st->settle_blend      = 0.0f;

        const float p_free_cmd = alg_clampf(st->free_anchor_rad + grav_free_rad, p_act - 0.95f, p_act + 0.95f);
        st->p_cmd_latched = alg_clampf(p_free_cmd, -pmax, pmax);
        st->v_cmd_prev    = 0.0f;
        st->kd_eff        = kd_free;

        *out_p_cmd  = st->p_cmd_latched;
        *out_v_cmd  = 0.0f;
        *out_kp_cmd = kp_free;
        *out_kd_cmd = kd_free;
        *out_tor_ff = 0.0f;
        return;
    }

    /* 从零力拖动退出回正常闭环模式时的无缝力矩移交 */
    if (st->was_freedrive) {
        const float held_nm = k_freedrive_kp[idx] * (st->p_cmd_latched - p_act);
        const float eq_rad  = alg_clampf(held_nm / fmaxf(2.0f, kp_normal),
                                         -k_max_grav_hold_rad[idx], k_max_grav_hold_rad[idx]);
        *io_target_rad        = p_act;
        *ref_pos_rad          = p_act;
        *ref_vel_rads         = 0.0f;
        st->smooth_target_rad = p_act;
        st->smooth_target_vel = 0.0f;
        st->dob_z             = eq_rad;
        st->grav_hold_rad     = eq_rad;
        st->pos_trim_i_rad    = 0.0f;
        st->pos_corr_rad      = eq_rad;
        st->p_cmd_latched     = alg_clampf(p_act + eq_rad, -pmax, pmax);
        st->hold_locked       = 0U;
        st->was_freedrive     = 0U;
    }

    /* ======================== 分支 B：高精度闭环轨迹跟踪与防回弹模式 ======================== */

    /* 1. 关节软限位目标保护 */
    if (use_soft_lim && soft_min_rad < soft_max_rad) {
        const float lo = (fb_fresh && p_act < soft_min_rad) ? (p_act - 0.03f) : soft_min_rad;
        const float hi = (fb_fresh && p_act > soft_max_rad) ? (p_act + 0.03f) : soft_max_rad;
        *io_target_rad = alg_clampf(*io_target_rad, lo, hi);
    }
    const float target_rad = *io_target_rad;
    const float j_eff      = k_joint_eff_inertia[idx];

    /* 2. 轨迹生成：若该轴正处于 7 轴同步五次 S 曲线模式，直接使用已同步步进的 ref_pos/ref_vel 并叠加惯性加速度前馈；
     *    否则运行高带宽过阻尼预滤波 + C1 连续抛物线实时点动规划器 */
    float traj_dyn_ff_rad = 0.0f;
    if (sync_traj_active) {
        st->smooth_target_rad = *ref_pos_rad;
        st->smooth_target_vel = *ref_vel_rads;

        const float kp_ff_safe = fmaxf(3.0f, kp_normal);
        const float visc_b = (idx <= 1U) ? 0.36f : ((idx <= 3U) ? 0.20f : 0.09f);
        if (isfinite(ref_acc_rads2)) {
            traj_dyn_ff_rad = alg_clampf((j_eff * ref_acc_rads2 + visc_b * (*ref_vel_rads)) / kp_ff_safe,
                                         -0.20f, 0.20f);
        }
    } else {
        if (use_kf) {
            const float r_scale = alg_clampf(params->kf_r_scale, 0.2f, 5.0f);
            const float wn_base = (idx <= 1U) ? 24.0f : ((idx <= 3U) ? 30.0f : 38.0f);
            const float wn = wn_base / sqrtf(r_scale);
            const float sp_acc = wn * wn * (target_rad - st->smooth_target_rad) - 2.15f * wn * st->smooth_target_vel;
            st->smooth_target_vel += sp_acc * dt;
            st->smooth_target_rad += st->smooth_target_vel * dt;
        } else {
            st->smooth_target_rad = target_rad;
            st->smooth_target_vel = 0.0f;
        }

        const float v_lim = fmaxf(0.15f, max_vel);
        const float a_lim = fmaxf(0.50f, max_acc);
        const float e_traj = st->smooth_target_rad - (*ref_pos_rad);
        const float abs_e  = fabsf(e_traj);

        const float dec_ratio = (idx <= 1U) ? 0.72f : ((idx <= 3U) ? 0.84f : 0.94f);
        const float a_dec  = fminf(dec_ratio * a_lim, 0.62f * fmaxf(1.0f, kp_normal) / fmaxf(0.015f, j_eff));
        const float kv_lin = (idx <= 1U) ? 6.2f : 7.5f;
        const float e_lin  = a_dec / (kv_lin * kv_lin);

        float v_des = 0.0f;
        if (abs_e <= e_lin) {
            v_des = kv_lin * e_traj;
        } else {
            const float brake_v = sqrtf(2.0f * a_dec * (abs_e - 0.5f * e_lin));
            v_des = (e_traj >= 0.0f) ? brake_v : -brake_v;
        }
        v_des = alg_clampf(v_des, -v_lim, v_lim);

        const float max_dv = ((idx <= 1U) ? 0.92f : 1.0f) * a_lim * dt;
        const float v_old  = *ref_vel_rads;
        const float dv     = alg_clampf(v_des - v_old, -max_dv, max_dv);
        const float acc_now = (dt > 1.0e-5f) ? (dv / dt) : 0.0f;
        *ref_vel_rads      = v_old + dv;
        *ref_pos_rad      += 0.5f * (v_old + (*ref_vel_rads)) * dt;

        const float kp_ff_safe = fmaxf(3.0f, kp_normal);
        const float visc_b = (idx <= 1U) ? 0.30f : ((idx <= 3U) ? 0.16f : 0.07f);
        traj_dyn_ff_rad = alg_clampf((0.75f * j_eff * acc_now + visc_b * (*ref_vel_rads)) / kp_ff_safe,
                                     -0.16f, 0.16f);

        if (abs_e < 6.0e-5f && fabsf(*ref_vel_rads) < 8.0e-4f) {
            *ref_pos_rad  = st->smooth_target_rad;
            *ref_vel_rads = 0.0f;
            traj_dyn_ff_rad = 0.0f;
        }
    }

    if (fb_fresh) {
        const float max_lead = k_max_traj_lead_rad[idx];
        *ref_pos_rad = alg_clampf(*ref_pos_rad, p_act - max_lead, p_act + max_lead);
    }

    /* 3. 3D 耦合重力模型前馈 + PV-DOB 残差观测 + 0.12° 靶心静稳锁存 */
    const float e_goal    = target_rad - p_act;
    const float abs_goal  = fabsf(e_goal);
    const float abs_v_act = fabsf(v_act);
    const float abs_v_ref = fabsf(*ref_vel_rads);

    if (fb_fresh && !sync_traj_active) {
        if (st->hold_locked) {
            if (abs_goal > FB_LOCK_EXIT_RAD || abs_v_ref > 0.010f) {
                st->hold_locked = 0U;
            }
        } else {
            if (abs_goal < FB_LOCK_ENTER_RAD && abs_v_act < 0.022f && abs_v_ref < 0.004f) {
                st->hold_locked = 1U;
            }
        }
    } else {
        st->hold_locked = 0U;
    }

    if (fb_fresh && (use_grav || use_fb)) {
        if (!st->hold_locked) {
            const float max_gh  = k_max_grav_hold_rad[idx];
            const float kp_safe = fmaxf(2.0f, kp_normal);

            if (use_grav) {
                const float g_scale = alg_clampf(params->grav_scale, 0.0f, 2.5f);
                /* 3D 空间耦合重力前馈偏置 (已标定时零滞后响应肘部屈伸与大臂挥摆耦合) */
                float d_3d = 0.0f;
                if (use_3d_ff) {
                    d_3d = alg_clampf((model_grav_nm * g_scale) / kp_safe, -max_gh * 0.88f, max_gh * 0.88f);
                }

                /* PV-DOB 动量扰动观测器：提取总外负载等效偏置角 (提升带宽加快负载跟随) */
                const float wo     = (idx <= 1U) ? 11.5f : 14.5f;
                const float gain_v = (wo * j_eff) / kp_safe;
                const float spring_def = (st->p_cmd_latched - p_act - traj_dyn_ff_rad)
                                       + (st->kd_eff / kp_safe) * (st->v_cmd_prev - v_act);
                st->dob_z += wo * (spring_def + gain_v * v_act - st->dob_z) * dt;
                st->dob_z  = alg_clampf(st->dob_z, -(max_gh + 0.22f), (max_gh + 0.22f));
                const float d_dob = alg_clampf(st->dob_z - gain_v * v_act, -max_gh, max_gh);

                if (use_3d_ff) {
                    /* 复合前馈：瞬态由 3D 耦合重力模型零延迟支撑，稳态融合 DOB 补偿摩擦与未知负载 */
                    const float res_dob = alg_clampf(d_dob - d_3d, -0.38f, 0.38f);
                    st->grav_hold_rad = alg_clampf(d_3d + 0.72f * res_dob, -max_gh, max_gh);
                } else {
                    const float dob_gain = alg_clampf(0.86f * alg_clampf(g_scale, 0.0f, 1.15f), 0.0f, 0.93f);
                    st->grav_hold_rad = dob_gain * d_dob;
                }
            } else {
                st->dob_z         = 0.0f;
                st->grav_hold_rad = 0.0f;
            }

            if (use_fb) {
                float soft_gate = 1.0f;
                if (!sync_traj_active && abs_v_ref < 0.015f && abs_goal < FB_SOFT_TAPER_RAD) {
                    if (abs_goal <= FB_LOCK_ENTER_RAD && abs_v_act < 0.022f) {
                        soft_gate = 0.0f;
                    } else {
                        const float u = alg_clampf((abs_goal - FB_LOCK_ENTER_RAD) / (FB_SOFT_TAPER_RAD - FB_LOCK_ENTER_RAD), 0.0f, 1.0f);
                        /* 保持至少 32% 精修推进力直至跨入 0.12° 靶心，彻底消除减速器静摩擦残余死区 */
                        soft_gate = 0.32f + 0.68f * u;
                    }
                }
                const float e_fb     = (*ref_pos_rad) - p_act;
                const float t_lead   = (idx <= 1U) ? 0.13f : 0.075f;
                const float e_damped = e_fb - t_lead * (v_act - (*ref_vel_rads));
                const float ki       = ((idx <= 1U) ? 0.76f : 0.72f) * alg_clampf(params->fb_ki, 0.0f, 5.0f);
                const float max_ti   = (idx <= 1U) ? 0.34f : 0.24f;

                st->pos_trim_i_rad += ki * soft_gate * e_damped * dt;
                st->pos_trim_i_rad  = alg_clampf(st->pos_trim_i_rad, -max_ti, max_ti);
                st->err_lpf_rad     = e_fb;
            } else {
                st->pos_trim_i_rad = 0.0f;
                st->err_lpf_rad    = 0.0f;
            }

            const float max_corr = k_max_total_corr_rad[idx];
            const float total_corr = alg_clampf(st->grav_hold_rad + st->pos_trim_i_rad, -max_corr, max_corr);
            st->pos_corr_rad = total_corr * st->enable_ramp;
        }
    } else if (!use_grav && !use_fb) {
        st->dob_z          = 0.0f;
        st->err_lpf_rad    = 0.0f;
        st->grav_hold_rad  = 0.0f;
        st->pos_trim_i_rad = 0.0f;
        st->pos_corr_rad   = 0.0f;
    }

    /* 4. 敏捷巡航阻尼 + 临近靶心防回弹制动 + 静稳静音阻尼 */
    if (fb_fresh && st->hold_locked && abs_v_act < 0.022f && abs_v_ref < 0.004f) {
        st->settle_blend = alg_clampf(st->settle_blend + dt * 5.5f, 0.0f, 1.0f);
    } else if (!st->hold_locked || abs_v_act > 0.035f || abs_v_ref > 0.012f) {
        st->settle_blend = alg_clampf(st->settle_blend - dt * 32.0f, 0.0f, 1.0f);
    }

    float kd_target = kd_base * k_joint_damping_scale[idx];
    float v_cmd_eff = *ref_vel_rads;

    if (use_ar) {
        const float crit_sqrt  = sqrtf(fmaxf(0.5f, kp_normal) * j_eff);
        const float kd_transit = (sync_traj_active ? 1.28f : 1.38f) * crit_sqrt;
        float kd_active = fmaxf(kd_target, kd_transit);

        if (fb_fresh) {
            const float brake_zone = (idx <= 1U) ? 0.165f : ((idx <= 3U) ? 0.110f : 0.080f);
            if (abs_goal < brake_zone) {
                const float prox = 1.0f - (abs_goal / brake_zone);
                const float ar_gain = alg_clampf(params->anti_rebound_gain, 1.0f, 3.0f);
                const float kd_brake = (1.95f + 0.22f * (ar_gain - 1.0f)) * crit_sqrt;
                kd_active = kd_transit + (prox * prox) * (kd_brake - kd_transit);

                if ((e_goal * v_act) < -0.002f) {
                    kd_active *= 1.28f;
                }
            }
        }

        const float kd_quiet = fmaxf(kd_base * k_joint_damping_scale[idx], 1.08f * crit_sqrt);
        kd_target = kd_active + st->settle_blend * (kd_quiet - kd_active);
    }

    if (st->hold_locked || abs_v_ref < 0.006f) {
        v_cmd_eff = 0.0f;
    }

    kd_target = alg_clampf(kd_target, KD_MIN, KD_MAX);
    const float alpha_kd = dt / (0.008f + dt);
    st->kd_eff = alg_clampf(st->kd_eff + alpha_kd * (kd_target - st->kd_eff), KD_MIN, KD_MAX);

    /* 5. 指令锁存与安全压差钳位输出 (叠加轨迹动态惯性前馈) */
    if (!st->hold_locked || !fb_fresh) {
        float p_cmd = (*ref_pos_rad) + st->pos_corr_rad + traj_dyn_ff_rad;
        if (fb_fresh) {
            const float max_gap = k_max_cmd_gap_rad[idx];
            p_cmd = alg_clampf(p_cmd, p_act - max_gap, p_act + max_gap);
        }
        st->p_cmd_latched = alg_clampf(p_cmd, -pmax, pmax);
    }

    st->v_cmd_prev = alg_clampf(v_cmd_eff, -vmax, vmax);

    *out_p_cmd  = st->p_cmd_latched;
    *out_v_cmd  = st->v_cmd_prev;
    *out_kp_cmd = kp_normal;
    *out_kd_cmd = st->kd_eff;
    *out_tor_ff = 0.0f;
}
