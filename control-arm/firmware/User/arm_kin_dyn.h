/**
  ******************************************************************************
  * @file    arm_kin_dyn.h
  * @brief   7-DOF 机械臂三维耦合动力学重力引擎、极性/零偏 Flash 标定存储、
  *          关节软限位保护与 7 轴等时同步五次 S 曲线轨迹规划模块
  ******************************************************************************
  */

#ifndef __ARM_KIN_DYN_H__
#define __ARM_KIN_DYN_H__

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ARM_KIN_NUM_JOINTS  7U

/**
  * @brief 关节极性、机械零偏与软限位掉电保存配置结构体 (存储于 STM32H7 Flash Sector 7)
  */
typedef struct {
    uint32_t magic;                             /* 魔数校验 0x444D4137 ("DMA7") */
    uint8_t  calibrated;                        /* 1 = 已完成实机零位/极性标定 */
    uint8_t  reserved[3];
    int8_t   dir_sign[ARM_KIN_NUM_JOINTS];      /* 实机相对 URDF 旋转极性 (+1 或 -1) */
    int8_t   pad_sign;
    float    zero_offset_rad[ARM_KIN_NUM_JOINTS]; /* 自然垂直下垂姿态对应的电机反馈角 (rad) */
    float    soft_min_deg[ARM_KIN_NUM_JOINTS];  /* 关节软限位下限 (°) */
    float    soft_max_deg[ARM_KIN_NUM_JOINTS];  /* 关节软限位上限 (°) */
    uint32_t checksum;                          /* FNV-1a 32-bit 完整性校验 */
} arm_nvm_config_t;

/**
  * @brief 7 轴等时同步状态衔接五次多项式 S 曲线规划器状态
  *        q(tau) = c0 + c1*tau + c2*tau^2 + c3*tau^3 + c4*tau^4 + c5*tau^5, tau in [0, 1]
  */
typedef struct {
    uint8_t active_mask;                        /* 位掩码: bit i = 1 表示关节 i 正在执行同步 S 曲线 */
    float   duration_s;                         /* 7 轴统一同步总时长 T (s) */
    float   elapsed_s;                          /* 已运行时长 t (s) */
    float   c0[ARM_KIN_NUM_JOINTS];
    float   c1[ARM_KIN_NUM_JOINTS];
    float   c2[ARM_KIN_NUM_JOINTS];
    float   c3[ARM_KIN_NUM_JOINTS];
    float   c4[ARM_KIN_NUM_JOINTS];
    float   c5[ARM_KIN_NUM_JOINTS];
    float   goal_rad[ARM_KIN_NUM_JOINTS];
} arm_sync_traj_t;

/**
  * @brief 初始化默认标定参数与软限位，并尝试从内部 Flash Sector 7 加载历史保存配置
  */
void arm_nvm_init_and_load(arm_nvm_config_t *cfg);

/**
  * @brief 将当前标定参数与软限位安全写入 STM32H7 Flash Sector 7 (0x080E0000)
  * @retval 0 = 成功, 1 = 失败
  */
uint8_t arm_nvm_save_to_flash(arm_nvm_config_t *cfg);

/**
  * @brief 按软限位安全钳位目标角度 (若关节使能初始位置在限位外，自动单侧拓宽防突跳)
  */
float arm_soft_limit_clamp_rad(uint32_t idx,
                               float target_rad,
                               float current_rad,
                               const arm_nvm_config_t *cfg,
                               uint8_t soft_limit_enabled);

/**
  * @brief 基于 arm4.csv 精确 CAD 质量与质心参数，实时解算全臂 7 轴三维空间耦合重力矩 (电机坐标系 Nm)
  *        STM32H723 @ 480MHz 硬件 FPU 单次耗时 < 8us
  */
void arm_dyn_compute_gravity_motor(const float q_motor_rad[ARM_KIN_NUM_JOINTS],
                                   const arm_nvm_config_t *cfg,
                                   float tau_motor_nm_out[ARM_KIN_NUM_JOINTS]);

/**
  * @brief 初始化同步轨迹规划器
  */
void arm_sync_traj_init(arm_sync_traj_t *tr);

/**
  * @brief 取消单轴或全部关节的同步轨迹状态 (切回单轴实时点动跟随)
  */
void arm_sync_traj_cancel_joint(arm_sync_traj_t *tr, uint32_t idx);
void arm_sync_traj_cancel_all(arm_sync_traj_t *tr);

/**
  * @brief 规划 7 轴等时同步五次 S 曲线 (平滑衔接当前位置/速度/加速度，同起同停零冲击)
  */
void arm_sync_traj_plan(arm_sync_traj_t *tr,
                        uint8_t enabled_mask,
                        const float cur_pos_rad[ARM_KIN_NUM_JOINTS],
                        const float cur_vel_rads[ARM_KIN_NUM_JOINTS],
                        const float cur_acc_rads2[ARM_KIN_NUM_JOINTS],
                        const float goal_rad[ARM_KIN_NUM_JOINTS],
                        const float max_vel_rads[ARM_KIN_NUM_JOINTS],
                        const float max_acc_rads2[ARM_KIN_NUM_JOINTS],
                        float req_duration_s);

/**
  * @brief 2ms 步进推进 7 轴等时同步 S 曲线，输出平滑参考位置/速度/加速度
  */
void arm_sync_traj_step_2ms(arm_sync_traj_t *tr,
                            float dt,
                            float ref_pos_rad[ARM_KIN_NUM_JOINTS],
                            float ref_vel_rads[ARM_KIN_NUM_JOINTS],
                            float ref_acc_rads2[ARM_KIN_NUM_JOINTS]);

#ifdef __cplusplus
}
#endif

#endif /* __ARM_KIN_DYN_H__ */
