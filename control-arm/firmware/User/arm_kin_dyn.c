/**
  ******************************************************************************
  * @file    arm_kin_dyn.c
  * @brief   7-DOF 机械臂三维空间耦合重力解算、Flash 标定持久化与 7 轴同步五次 S 曲线实现
  ******************************************************************************
  */

#include "arm_kin_dyn.h"
#include "main.h"
#include <math.h>
#include <string.h>

#define ARM_NVM_MAGIC         0x444D4137UL
#define ARM_NVM_FLASH_ADDR    0x080E0000UL  /* STM32H723 Bank1 Sector 7 起始地址 (最后 128KB 扇区) */
#define DEG2RAD_F             0.01745329252f
#define RAD2DEG_F             57.295779513f

typedef struct {
    float origin[3];
    float rpy[3];
    float axis_z;
    float mass;
    float com[3];
    float hang_zero_off_rad;
} arm_urdf_link_t;

/* 严格源自 models/arm4/urdf/arm4.csv 的实测 CAD 运动学、连杆质量与质心参数 (总臂重 2.04kg) */
static const arm_urdf_link_t k_arm4_links[ARM_KIN_NUM_JOINTS] = {
    { {  0.0000000f,  0.0000000f,  0.0717000f }, {  0.000000f,  0.000000f,  2.641200f },  1.0f, 0.506844f, {  0.0012917f, -0.0055834f, -0.0037120f }, -69.0f * DEG2RAD_F },
    { { -0.0040020f,  0.0357770f,  0.0631510f }, { -1.570796f,  0.000000f,  0.111400f },  1.0f, 0.562933f, {  0.0012110f, -0.0229299f, -0.0233508f }, -88.0f * DEG2RAD_F },
    { {  0.0033479f, -0.0639120f, -0.0270000f }, {  1.518500f,  1.570796f,  0.000000f },  1.0f, 0.168590f, { -0.0026510f, -0.0030017f,  0.0795518f },   0.0f },
    { {  0.0163850f,  0.0208740f,  0.1540000f }, { -1.570796f,  0.032332f, -0.665500f }, -1.0f, 0.307003f, { -0.0022490f, -0.0370174f, -0.0229230f },   0.0f },
    { { -0.0052210f, -0.0878450f, -0.0283030f }, {  1.570796f, -0.629920f, -0.059364f }, -1.0f, 0.138560f, { -0.0054976f,  0.0007320f,  0.0339584f },   0.0f },
    { {  0.0243190f, -0.0032074f,  0.0380000f }, { -1.570796f,  0.064570f, -1.701900f }, -1.0f, 0.276799f, {  0.0030735f, -0.0631810f, -0.0214954f },   0.0f },
    { {  0.0373270f, -0.1174300f, -0.0266000f }, {  1.570796f, -1.528300f,  1.649300f }, -1.0f, 0.077491f, {  0.0000038f, -0.0000027f, -0.0190270f },   0.0f }
};

/* 默认安全关节软限位 (°) */
static const float k_default_soft_min_deg[ARM_KIN_NUM_JOINTS] = {
    -175.0f, -165.0f, -170.0f, -160.0f, -175.0f, -135.0f, -180.0f
};
static const float k_default_soft_max_deg[ARM_KIN_NUM_JOINTS] = {
     175.0f,  165.0f,  170.0f,  160.0f,  175.0f,  135.0f,  180.0f
};

static uint32_t calc_nvm_checksum(const arm_nvm_config_t *cfg)
{
    const uint8_t *bytes = (const uint8_t *)cfg;
    const size_t len = sizeof(arm_nvm_config_t) - sizeof(uint32_t);
    uint32_t hash = 2166136261UL;
    for (size_t i = 0U; i < len; i++) {
        hash ^= bytes[i];
        hash *= 16777619UL;
    }
    return hash;
}

static void set_nvm_defaults(arm_nvm_config_t *cfg)
{
    memset(cfg, 0, sizeof(arm_nvm_config_t));
    cfg->magic = ARM_NVM_MAGIC;
    cfg->calibrated = 0U;
    for (uint32_t i = 0U; i < ARM_KIN_NUM_JOINTS; i++) {
        cfg->dir_sign[i]        = 1;
        cfg->zero_offset_rad[i] = 0.0f;
        cfg->soft_min_deg[i]    = k_default_soft_min_deg[i];
        cfg->soft_max_deg[i]    = k_default_soft_max_deg[i];
    }
    cfg->checksum = calc_nvm_checksum(cfg);
}

void arm_nvm_init_and_load(arm_nvm_config_t *cfg)
{
    if (cfg == NULL) return;

    const arm_nvm_config_t *flash_cfg = (const arm_nvm_config_t *)ARM_NVM_FLASH_ADDR;
    if (flash_cfg->magic == ARM_NVM_MAGIC &&
        flash_cfg->checksum == calc_nvm_checksum(flash_cfg)) {
        memcpy(cfg, flash_cfg, sizeof(arm_nvm_config_t));
        /* 防御性参数合法性校验 */
        for (uint32_t i = 0U; i < ARM_KIN_NUM_JOINTS; i++) {
            if (cfg->dir_sign[i] != 1 && cfg->dir_sign[i] != -1) {
                cfg->dir_sign[i] = 1;
            }
            if (!isfinite(cfg->zero_offset_rad[i]) || fabsf(cfg->zero_offset_rad[i]) > 15.0f) {
                cfg->zero_offset_rad[i] = 0.0f;
            }
            if (!isfinite(cfg->soft_min_deg[i]) || !isfinite(cfg->soft_max_deg[i]) ||
                cfg->soft_min_deg[i] >= cfg->soft_max_deg[i] - 5.0f ||
                cfg->soft_min_deg[i] < -360.0f || cfg->soft_max_deg[i] > 360.0f) {
                cfg->soft_min_deg[i] = k_default_soft_min_deg[i];
                cfg->soft_max_deg[i] = k_default_soft_max_deg[i];
            }
        }
        return;
    }

    set_nvm_defaults(cfg);
}

uint8_t arm_nvm_save_to_flash(arm_nvm_config_t *cfg)
{
    if (cfg == NULL) return 1U;

    cfg->magic = ARM_NVM_MAGIC;
    cfg->checksum = calc_nvm_checksum(cfg);

    /* STM32H7 Flash 按 256-bit (32 字节) FlashWord 编程，准备 32B 对齐缓冲 */
    uint8_t aligned_buf[128] __attribute__((aligned(32)));
    memset(aligned_buf, 0xFF, sizeof(aligned_buf));
    memcpy(aligned_buf, cfg, sizeof(arm_nvm_config_t));

    HAL_FLASH_Unlock();

    FLASH_EraseInitTypeDef erase = {0};
    uint32_t sector_err = 0U;
    erase.TypeErase    = FLASH_TYPEERASE_SECTORS;
    erase.Banks        = FLASH_BANK_1;
    erase.Sector       = FLASH_SECTOR_7;
    erase.NbSectors    = 1U;
#if defined(FLASH_VOLTAGE_RANGE_3)
    erase.VoltageRange = FLASH_VOLTAGE_RANGE_3;
#endif

    if (HAL_FLASHEx_Erase(&erase, &sector_err) != HAL_OK) {
        HAL_FLASH_Lock();
        return 1U;
    }

    const uint32_t num_words = (uint32_t)((sizeof(arm_nvm_config_t) + 31U) / 32U);
    for (uint32_t w = 0U; w < num_words; w++) {
        uint32_t dst_addr = ARM_NVM_FLASH_ADDR + w * 32U;
        uint32_t src_addr = (uint32_t)(uintptr_t)(&aligned_buf[w * 32U]);
        if (HAL_FLASH_Program(FLASH_TYPEPROGRAM_FLASHWORD, dst_addr, src_addr) != HAL_OK) {
            HAL_FLASH_Lock();
            return 1U;
        }
    }

    HAL_FLASH_Lock();
    return 0U;
}

float arm_soft_limit_clamp_rad(uint32_t idx,
                               float target_rad,
                               float current_rad,
                               const arm_nvm_config_t *cfg,
                               uint8_t soft_limit_enabled)
{
    if (!soft_limit_enabled || cfg == NULL || idx >= ARM_KIN_NUM_JOINTS) {
        return target_rad;
    }

    float lo_rad = cfg->soft_min_deg[idx] * DEG2RAD_F;
    float hi_rad = cfg->soft_max_deg[idx] * DEG2RAD_F;

    /* 安全保护：若当前物理角度已在软限位之外，允许向限位内侧回归，绝不在使能瞬间强行拉扯 */
    if (isfinite(current_rad)) {
        if (current_rad < lo_rad) lo_rad = current_rad - 0.035f;
        if (current_rad > hi_rad) hi_rad = current_rad + 0.035f;
    }

    if (target_rad < lo_rad) return lo_rad;
    if (target_rad > hi_rad) return hi_rad;
    return target_rad;
}

void arm_dyn_compute_gravity_motor(const float q_motor_rad[ARM_KIN_NUM_JOINTS],
                                   const arm_nvm_config_t *cfg,
                                   float tau_motor_nm_out[ARM_KIN_NUM_JOINTS])
{
    if (q_motor_rad == NULL || tau_motor_nm_out == NULL) return;

    /* 双臂台架右臂正交水平侧装旋转矩阵 Ry(+pi/2): Z -> +X, Y -> +Y(竖直向上), X -> -Z */
    float Rp[3][3] = {
        {  0.0f, 0.0f, 1.0f },
        {  0.0f, 1.0f, 0.0f },
        { -1.0f, 0.0f, 0.0f }
    };
    float pp[3] = { 0.0f, 0.0f, 0.0f };

    float j_pos[ARM_KIN_NUM_JOINTS][3];
    float j_axis[ARM_KIN_NUM_JOINTS][3];
    float l_com[ARM_KIN_NUM_JOINTS][3];

    for (uint32_t i = 0U; i < ARM_KIN_NUM_JOINTS; i++) {
        const arm_urdf_link_t *L = &k_arm4_links[i];

        const float px = pp[0] + Rp[0][0] * L->origin[0] + Rp[0][1] * L->origin[1] + Rp[0][2] * L->origin[2];
        const float py = pp[1] + Rp[1][0] * L->origin[0] + Rp[1][1] * L->origin[1] + Rp[1][2] * L->origin[2];
        const float pz = pp[2] + Rp[2][0] * L->origin[0] + Rp[2][1] * L->origin[1] + Rp[2][2] * L->origin[2];
        j_pos[i][0] = px;
        j_pos[i][1] = py;
        j_pos[i][2] = pz;

        const float cr = cosf(L->rpy[0]), sr = sinf(L->rpy[0]);
        const float cp = cosf(L->rpy[1]), sp = sinf(L->rpy[1]);
        const float cy = cosf(L->rpy[2]), sy = sinf(L->rpy[2]);

        const float Rrpy[3][3] = {
            { cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr },
            { sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr },
            { -sp,     cp * sr,                cp * cr                }
        };

        float Rorig[3][3];
        for (uint32_t r = 0U; r < 3U; r++) {
            for (uint32_t c = 0U; c < 3U; c++) {
                Rorig[r][c] = Rp[r][0] * Rrpy[0][c] + Rp[r][1] * Rrpy[1][c] + Rp[r][2] * Rrpy[2][c];
            }
        }

        j_axis[i][0] = L->axis_z * Rorig[0][2];
        j_axis[i][1] = L->axis_z * Rorig[1][2];
        j_axis[i][2] = L->axis_z * Rorig[2][2];

        const float s_dir = (cfg != NULL && cfg->dir_sign[i] < 0) ? -1.0f : 1.0f;
        const float z_off = (cfg != NULL) ? cfg->zero_offset_rad[i] : 0.0f;
        const float q_urdf = s_dir * (q_motor_rad[i] - z_off);

        const float th = L->axis_z * (q_urdf + L->hang_zero_off_rad);
        const float ct = cosf(th), st = sinf(th);

        float Rlink[3][3];
        for (uint32_t r = 0U; r < 3U; r++) {
            Rlink[r][0] =  Rorig[r][0] * ct + Rorig[r][1] * st;
            Rlink[r][1] = -Rorig[r][0] * st + Rorig[r][1] * ct;
            Rlink[r][2] =  Rorig[r][2];
        }

        l_com[i][0] = px + Rlink[0][0] * L->com[0] + Rlink[0][1] * L->com[1] + Rlink[0][2] * L->com[2];
        l_com[i][1] = py + Rlink[1][0] * L->com[0] + Rlink[1][1] * L->com[1] + Rlink[1][2] * L->com[2];
        l_com[i][2] = pz + Rlink[2][0] * L->com[0] + Rlink[2][1] * L->com[1] + Rlink[2][2] * L->com[2];

        memcpy(Rp, Rlink, sizeof(Rp));
        pp[0] = px;
        pp[1] = py;
        pp[2] = pz;
    }

    /* 抵抗竖直向下重力 (g = -9.80665 * Y_world) 所需的关节保持力矩:
     * tau_hold_i = axis_i . sum_{k >= i} ( (com_k - pos_i) x (0, +m_k*g, 0) ) */
    for (uint32_t i = 0U; i < ARM_KIN_NUM_JOINTS; i++) {
        float tau_u = 0.0f;
        const float ax = j_axis[i][0];
        const float az = j_axis[i][2];
        const float px = j_pos[i][0];
        const float pz = j_pos[i][2];

        for (uint32_t k = i; k < ARM_KIN_NUM_JOINTS; k++) {
            const float rx = l_com[k][0] - px;
            const float rz = l_com[k][2] - pz;
            const float fy = k_arm4_links[k].mass * 9.80665f;
            tau_u += fy * (az * rx - ax * rz);
        }

        const float s_dir = (cfg != NULL && cfg->dir_sign[i] < 0) ? -1.0f : 1.0f;
        tau_motor_nm_out[i] = s_dir * tau_u;
    }
}

void arm_sync_traj_init(arm_sync_traj_t *tr)
{
    if (tr == NULL) return;
    memset(tr, 0, sizeof(arm_sync_traj_t));
}

void arm_sync_traj_cancel_joint(arm_sync_traj_t *tr, uint32_t idx)
{
    if (tr == NULL || idx >= ARM_KIN_NUM_JOINTS) return;
    tr->active_mask &= (uint8_t)~(1U << idx);
}

void arm_sync_traj_cancel_all(arm_sync_traj_t *tr)
{
    if (tr == NULL) return;
    tr->active_mask = 0U;
}

void arm_sync_traj_plan(arm_sync_traj_t *tr,
                        uint8_t enabled_mask,
                        const float cur_pos_rad[ARM_KIN_NUM_JOINTS],
                        const float cur_vel_rads[ARM_KIN_NUM_JOINTS],
                        const float cur_acc_rads2[ARM_KIN_NUM_JOINTS],
                        const float goal_rad[ARM_KIN_NUM_JOINTS],
                        const float max_vel_rads[ARM_KIN_NUM_JOINTS],
                        const float max_acc_rads2[ARM_KIN_NUM_JOINTS],
                        float req_duration_s)
{
    if (tr == NULL || enabled_mask == 0U) return;

    /* 1. 以最慢关节所需时间计算全臂 7 轴统一同步时长 T_sync */
    float T = (isfinite(req_duration_s) && req_duration_s > 0.05f) ? req_duration_s : 0.08f;

    for (uint32_t i = 0U; i < ARM_KIN_NUM_JOINTS; i++) {
        if (!(enabled_mask & (1U << i))) continue;
        const float dq = fabsf(goal_rad[i] - cur_pos_rad[i]);
        const float vm = fmaxf(0.15f, max_vel_rads[i]);
        const float am = fmaxf(0.40f, max_acc_rads2[i]);

        /* 五次多项式峰值速度系数 1.875，峰值加速度系数 5.7735 */
        const float t_v = (1.875f * dq) / vm;
        const float t_a = sqrtf((5.7735f * dq) / am);
        if (t_v > T) T = t_v;
        if (t_a > T) T = t_a;
    }

    if (T > 15.0f) T = 15.0f;

    /* 2. 为每个使能关节生成 C2 状态连续 (衔接当前位置/速度/加速度，终点速度/加速度双归零) 的五次样条系数 */
    const float T2 = T * T;
    for (uint32_t i = 0U; i < ARM_KIN_NUM_JOINTS; i++) {
        if (!(enabled_mask & (1U << i))) continue;
        const float p0   = cur_pos_rad[i];
        const float v0T  = cur_vel_rads[i] * T;
        const float a0T2 = cur_acc_rads2[i] * T2;
        const float dp   = goal_rad[i] - p0;

        tr->c0[i] = p0;
        tr->c1[i] = v0T;
        tr->c2[i] = 0.5f * a0T2;
        tr->c3[i] =  10.0f * dp - 6.0f * v0T - 1.5f * a0T2;
        tr->c4[i] = -15.0f * dp + 8.0f * v0T + 1.5f * a0T2;
        tr->c5[i] =   6.0f * dp - 3.0f * v0T - 0.5f * a0T2;
        tr->goal_rad[i] = goal_rad[i];
    }

    tr->duration_s  = T;
    tr->elapsed_s   = 0.0f;
    tr->active_mask = enabled_mask;
}

void arm_sync_traj_step_2ms(arm_sync_traj_t *tr,
                            float dt,
                            float ref_pos_rad[ARM_KIN_NUM_JOINTS],
                            float ref_vel_rads[ARM_KIN_NUM_JOINTS],
                            float ref_acc_rads2[ARM_KIN_NUM_JOINTS])
{
    if (tr == NULL || tr->active_mask == 0U) return;

    tr->elapsed_s += dt;
    const float T = fmaxf(0.05f, tr->duration_s);

    if (tr->elapsed_s >= T) {
        for (uint32_t i = 0U; i < ARM_KIN_NUM_JOINTS; i++) {
            if (tr->active_mask & (1U << i)) {
                ref_pos_rad[i]   = tr->goal_rad[i];
                ref_vel_rads[i]  = 0.0f;
                ref_acc_rads2[i] = 0.0f;
            }
        }
        tr->active_mask = 0U;
        return;
    }

    const float u   = tr->elapsed_s / T;
    const float u2  = u * u;
    const float u3  = u2 * u;
    const float u4  = u3 * u;
    const float u5  = u4 * u;
    const float invT  = 1.0f / T;
    const float invT2 = invT * invT;

    for (uint32_t i = 0U; i < ARM_KIN_NUM_JOINTS; i++) {
        if (!(tr->active_mask & (1U << i))) continue;
        ref_pos_rad[i]   = tr->c0[i] + tr->c1[i] * u + tr->c2[i] * u2
                         + tr->c3[i] * u3 + tr->c4[i] * u4 + tr->c5[i] * u5;
        ref_vel_rads[i]  = (tr->c1[i] + 2.0f * tr->c2[i] * u + 3.0f * tr->c3[i] * u2
                         + 4.0f * tr->c4[i] * u3 + 5.0f * tr->c5[i] * u4) * invT;
        ref_acc_rads2[i] = (2.0f * tr->c2[i] + 6.0f * tr->c3[i] * u
                         + 12.0f * tr->c4[i] * u2 + 20.0f * tr->c5[i] * u3) * invT2;
    }
}
