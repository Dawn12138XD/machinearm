/**
  ******************************************************************************
  * @file    main.c
  * @brief   7-DOF 机械臂控制固件 — 串口桥接 + 全关节实时控制
  * @note    硬件：MC02 (STM32H723VGT6 @ 480 MHz)
  *          通信：FDCAN1 (1 Mbps, PD0/PD1) -> 电机 2, 5, 6, 7 (CAN ID 0x02, 0x05, 0x06, 0x07)
  *                FDCAN2 (1 Mbps, PB5/PB6) -> 电机 1, 3, 4 (CAN ID 0x01, 0x03, 0x04)
  *          供电：PC14 (XT30-1) -> 电机 2, 5, 6, 7
  *                PC13 (XT30-2) -> 电机 1, 3, 4
  *          上位机：USART1 (921600 baud) -> PC (Web Serial API 网页控制面板)
  *          协议：自定义低延迟二进制帧，详见 protocol_defs 区域
  ******************************************************************************
  */

#include "main.h"
#include "fdcan.h"
#include "gpio.h"
#include "spi.h"
#include "usart.h"
#include "tim.h"
#include "bsp_fdcan.h"
#include "dm_motor_drv.h"
#include "dm_motor_ctrl.h"
#include "arm_kin_dyn.h"
#include "arm_ctrl_alg.h"
#include "arm_lcd_ui.h"
#include <math.h>
#include <string.h>

/* USART -> checked motor-degree targets -> TIM3 MIT loop -> FDCAN.
 * FDCAN feedback -> legacy state / timed snapshot; Flash -> calibration report.
 * Control Arm: 150 ms maximum CAN age, 300 ms per-axis position lease. */
/* ======================== 电机数量 & ID 配置 ======================== */
#define NUM_JOINTS           7U

/* 各电机 CAN ID = 0x01 ~ 0x07，Master ID 统一设为 0x00 以简化过滤 */
#define MASTER_ID_COMMON     0x00U

/* 映射参数（与达妙调试工具对齐） */
#define DEFAULT_PMAX         12.5f
#define DEFAULT_VMAX         30.0f
#define DEFAULT_TMAX         10.0f

/* 控制参数 */
#define CONTROL_PERIOD_MS    2U
#define FEEDBACK_TIMEOUT_MS  500U
#define TEMP_PROTECT_LIMIT   80.0f
#define GUARDED_CAN_MAX_MS   150U
#define GUARDED_LEASE_MS     300U
#define GUARDED_STILL_RADS   0.025f

/* ======================== 串口协议定义 ======================== */
/*
 * 帧格式：[HEAD1][HEAD2][CMD][LEN][DATA...][CHKSUM]
 *   HEAD1 = 0xAA, HEAD2 = 0x55
 *   CMD   = 命令字节
 *   LEN   = DATA 区域字节数
 *   CHKSUM = CMD ^ LEN ^ DATA[0] ^ ... ^ DATA[LEN-1]
 *
 * 命令列表（PC → MCU）：
 *   0x01  使能单个电机        DATA: [motor_idx(1B)]
 *   0x02  失能单个电机        DATA: [motor_idx(1B)]
 *   0x03  使能所有电机        DATA: 无(LEN=0)
 *   0x04  失能所有电机(急停)   DATA: 无(LEN=0)
 *   0x10  MIT 位置控制         DATA: [motor_idx(1B)][pos_deg(4B float LE)]
 *   0x11  MIT 全参数控制       DATA: [motor_idx(1B)][pos(4B)][vel(4B)][kp(4B)][kd(4B)][tor(4B)]
 *   0x12  位置速度模式         DATA: [motor_idx(1B)][pos_rad(4B)][vel(4B)]
 *   0x13  速度模式             DATA: [motor_idx(1B)][vel(4B)]
 *   0x14  全关节 MIT 位置批量  DATA: [pos_deg_J1(4B)]...[pos_deg_J7(4B)] 共28字节
 *   0x20  保存零点             DATA: [motor_idx(1B)]
 *   0x21  清除错误             DATA: [motor_idx(1B)]
 *   0x30  查询所有电机状态     DATA: 无(LEN=0)
 *   0x31  设置控制模式         DATA: [motor_idx(1B)][mode(1B)]  mode:1=MIT,2=POS,3=SPD,4=PSI
 *   0xF0  心跳/ping           DATA: 无(LEN=0)
 *
 * 命令列表（MCU → PC）：
 *   0x80  单电机状态反馈       DATA: [idx(1B)][state(1B)][pos_deg(4B)][vel(4B)][tor(4B)][Tmos(4B)][Tcoil(4B)]
 *   0x81  全电机批量状态       DATA: 7 × [state(1B)][pos_deg(4B)][vel(4B)][tor(4B)][Tmos(4B)][Tcoil(4B)]
 *   0x82  命令应答(ACK/NACK)   DATA: [orig_cmd(1B)][result(1B)]  result: 0=OK, 1=ERR
 *   0xF1  心跳回复             DATA: 无(LEN=0)
 */

#define PROTO_HEAD1          0xAAU
#define PROTO_HEAD2          0x55U
#define PROTO_MAX_DATA       128U

/* PC→MCU 命令 */
#define CMD_ENABLE_ONE       0x01U
#define CMD_DISABLE_ONE      0x02U
#define CMD_ENABLE_ALL       0x03U
#define CMD_DISABLE_ALL      0x04U
#define CMD_MIT_POS          0x10U
#define CMD_MIT_FULL         0x11U
#define CMD_POS_MODE         0x12U
#define CMD_SPD_MODE         0x13U
#define CMD_MIT_POS_BATCH    0x14U
#define CMD_SET_COMPLIANCE   0x15U
#define CMD_SET_CTRL_ALG     0x16U
#define CMD_SYNC_MOVE        0x17U
#define CMD_SET_SOFT_LIMITS  0x18U
#define CMD_SET_DYN_CALIB    0x19U
#define CMD_SAVE_ZERO        0x20U
#define CMD_CLEAR_ERR        0x21U
#define CMD_GUARD_POS        0x2AU
#define CMD_GUARD_ENABLE     0x2BU
#define CMD_GUARD_HOLD       0x2CU
#define CMD_GUARD_ZERO       0x2DU
#define CMD_QUERY_ALL        0x30U
#define CMD_SET_MODE         0x31U
#define CMD_QUERY_TIMED      0x32U
#define CMD_PING             0xF0U

/* MCU→PC 命令 */
#define RSP_MOTOR_STATE      0x80U
#define RSP_ALL_STATE        0x81U
#define RSP_ACK              0x82U
#define RSP_DYN_CALIB        0x83U
#define RSP_TIMED_STATE      0x84U
#define RSP_PONG             0xF1U

/* ======================== 柔顺阻抗与防回弹闭环控制参数 ======================== */
/* 采用 3D 动力学重力补偿 + 惯性加速度前馈 + 事件驱动卡尔曼滤波 + 0.12° 靶心静稳锁存 */
#define MIT_KP_COMPLIANT     5.5f     /* 基础弹性刚度 Kp (肩/肘/腕分级放大，响应干脆) */
#define MIT_KD_COMPLIANT     0.45f    /* 基础速度阻尼系数 Kd (Nm/(rad/s)) */
#define MIT_MAX_VEL_DEFAULT  2.8f     /* 默认最大旋转角速度 (rad/s, 约 160°/s，敏捷利落) */
#define MIT_MAX_ACC_DEFAULT  9.5f     /* 默认最大旋转角加速度 (rad/s²，起步快速不拖沓) */

/* ======================== 全局状态 ======================== */
typedef struct {
    float target_pos_deg;    /* 目标位置 (°) */
    float target_pos_rad;    /* 目标位置 (rad) */
    float ref_pos_rad;       /* 平滑轨迹当前参考位置 (rad) */
    float ref_vel_rads;      /* 平滑轨迹当前参考速度 (rad/s) */
    float ref_acc_rads2;     /* 同步五次 S 曲线当前参考加速度 (rad/s²) */
    float raw_pos_rad;       /* CAN 原始反馈位置 (rad) */
    float raw_vel_rads;      /* CAN 原始反馈速度 (rad/s) */
    float raw_tor_nm;        /* CAN 原始反馈力矩 (Nm) */
    uint8_t fb_updated;      /* 新反馈到达标志 */
    float actual_pos_rad;    /* 卡尔曼滤波后位置 (rad) */
    float actual_pos_deg;    /* 卡尔曼滤波后位置 (°) */
    float actual_vel_rads;   /* 卡尔曼滤波后速度 (rad/s) */
    float actual_tor_nm;     /* 卡尔曼滤波后力矩 (Nm) */
    float temp_mos;
    float temp_coil;
    uint8_t state;           /* 0=失能, 1=使能 */
    uint8_t enabled;         /* 软件侧使能标记 */
    float kp;
    float kd;
    float max_vel;
    float max_acc;
} joint_state_t;

static volatile joint_state_t joints[NUM_JOINTS];
static arm_joint_alg_t g_alg[NUM_JOINTS];
static arm_alg_params_t g_alg_params;
static arm_nvm_config_t g_nvm_cfg;
static arm_sync_traj_t  g_sync_traj;
static volatile uint8_t guarded_mask;
static volatile uint32_t guarded_position_ms[NUM_JOINTS];

/* motor_num 枚举 → 关节索引映射 (Motor1=0 ... Motor7=6) */
static const motor_num joint_to_motor[NUM_JOINTS] = {
    Motor1, Motor2, Motor3, Motor4, Motor5, Motor6, Motor7
};

/* ======================== 硬件 FIFO 无锁环形串口接收队列 ======================== */
#define UART_RX_RING_SIZE    512U     /* 2 的幂：可无损缓存连续 13+ 帧同步轨迹长指令 */

typedef enum {
    RX_WAIT_HEAD1 = 0,
    RX_WAIT_HEAD2,
    RX_WAIT_CMD,
    RX_WAIT_LEN,
    RX_WAIT_DATA,
    RX_WAIT_CHKSUM
} rx_state_t;

static volatile uint8_t  g_uart_rx_ring[UART_RX_RING_SIZE];
static volatile uint16_t g_uart_rx_head = 0U;
static volatile uint16_t g_uart_rx_tail = 0U;

static rx_state_t rx_state = RX_WAIT_HEAD1;
static uint8_t    rx_cmd = 0U;
static uint8_t    rx_len = 0U;
static uint8_t    rx_data[PROTO_MAX_DATA];
static uint8_t    rx_data_idx = 0U;
static uint8_t    rx_chk = 0U;
static uint32_t   rx_last_byte_ms = 0U;

/* ======================== 统计 ======================== */
volatile uint32_t g_can_rx_count = 0U;
volatile uint32_t g_motor_tx_count = 0U;
volatile uint32_t g_motor_tx_errors = 0U;
volatile uint32_t g_feedback_count[NUM_JOINTS] = {0};
volatile uint32_t g_last_feedback_ms[NUM_JOINTS] = {0};
volatile uint32_t g_last_uart_rx_ms = 0U;

/* 外部函数声明 */
void SystemClock_Config(void);

/* ======================== 工具函数 ======================== */

static inline float deg2rad(float deg) { return deg * 0.0174532925f; }
static inline float rad2deg(float rad) { return rad * 57.2957795f;   }

static float clampf(float val, float lo, float hi) {
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

/* ======================== 串口发送 ======================== */

static void uart_send_frame(uint8_t cmd, const uint8_t *data, uint8_t len)
{
    uint8_t buf[4 + PROTO_MAX_DATA + 1]; /* HEAD1 HEAD2 CMD LEN DATA... CHKSUM */
    buf[0] = PROTO_HEAD1;
    buf[1] = PROTO_HEAD2;
    buf[2] = cmd;
    buf[3] = len;
    uint8_t chk = cmd ^ len;
    for (uint8_t i = 0; i < len; i++) {
        buf[4 + i] = data[i];
        chk ^= data[i];
    }
    buf[4 + len] = chk;

    /* 直接写入 USART1 硬件 TX FIFO，完全脱离 HAL Lock，绝不阻塞或干扰 RX 中断接收 */
    const uint16_t total = (uint16_t)(4U + len + 1U);
    const uint32_t t0 = HAL_GetTick();
    for (uint16_t i = 0U; i < total; i++) {
        while ((USART1->ISR & USART_ISR_TXE_TXFNF) == 0U) {
            if ((HAL_GetTick() - t0) > 8U) return;
        }
        USART1->TDR = buf[i];
    }
}

static void send_ack(uint8_t orig_cmd, uint8_t result)
{
    uint8_t d[2] = {orig_cmd, result};
    uart_send_frame(RSP_ACK, d, 2);
}

static void send_pong(void)
{
    uart_send_frame(RSP_PONG, NULL, 0);
}

static void send_dyn_calib_state(void)
{
    /* [calibrated(1B)][dir_sign(7B)][zero_deg(28B)][soft_min_x10(14B)][soft_max_x10(14B)] = 64 字节 */
    uint8_t d[64];
    d[0] = g_nvm_cfg.calibrated;
    for (uint32_t i = 0; i < NUM_JOINTS; i++) {
        d[1 + i] = (uint8_t)g_nvm_cfg.dir_sign[i];
        float z_deg = rad2deg(g_nvm_cfg.zero_offset_rad[i]);
        memcpy(&d[8 + i * 4], &z_deg, 4);
        int16_t smin10 = (int16_t)lroundf(g_nvm_cfg.soft_min_deg[i] * 10.0f);
        int16_t smax10 = (int16_t)lroundf(g_nvm_cfg.soft_max_deg[i] * 10.0f);
        memcpy(&d[36 + i * 2], &smin10, 2);
        memcpy(&d[50 + i * 2], &smax10, 2);
    }
    uart_send_frame(RSP_DYN_CALIB, d, 64);
}

/* 发送全部电机状态 (state=0x0F 表示 CAN 离线，0x00=在线待机，0x01=在线已使能，0x08..0x0E=电机故障码) */
static void send_all_motor_state(uint32_t now_ms)
{
    uint8_t d[NUM_JOINTS * 15];
    for (uint32_t i = 0; i < NUM_JOINTS; i++) {
        uint32_t base = i * 15;
        uint8_t can_online = (g_feedback_count[i] > 0U && (now_ms - g_last_feedback_ms[i] <= 600U)) ? 1U : 0U;
        d[base + 0] = can_online ? (joints[i].state & 0x0FU) : 0x0FU;
        float pos_deg = joints[i].actual_pos_deg;
        float vel = joints[i].actual_vel_rads;
        float tor = joints[i].actual_tor_nm;
        memcpy(&d[base + 1], &pos_deg, 4);
        memcpy(&d[base + 5], &vel, 4);
        memcpy(&d[base + 9], &tor, 4);
        d[base + 13] = (uint8_t)clampf(joints[i].temp_mos, 0.0f, 255.0f);
        d[base + 14] = (uint8_t)clampf(joints[i].temp_coil, 0.0f, 255.0f);
    }
    uart_send_frame(RSP_ALL_STATE, d, NUM_JOINTS * 15);
}

static uint8_t recent_can(uint32_t i, uint32_t now)
{
    return g_feedback_count[i] != 0U && now - g_last_feedback_ms[i] <= GUARDED_CAN_MAX_MS;
}

static void send_timed_motor_state(const uint8_t *nonce)
{
    uint8_t d[4 + NUM_JOINTS * 17 + 4];
    memcpy(d, nonce, 4);
    uint32_t irq = __get_PRIMASK();
    __disable_irq();
    uint32_t now = HAL_GetTick();
    for (uint32_t i = 0; i < NUM_JOINTS; i++) {
        uint8_t *record = &d[4 + i * 15];
        uint32_t age = g_feedback_count[i] ? now - g_last_feedback_ms[i] : UINT32_MAX;
        uint16_t age_ms = age < UINT16_MAX ? (uint16_t)age : UINT16_MAX;
        record[0] = age <= GUARDED_CAN_MAX_MS ? joints[i].state & 0x0FU : 0x0FU;
        const float values[] = {
            rad2deg(joints[i].raw_pos_rad), joints[i].raw_vel_rads, joints[i].raw_tor_nm,
        };
        memcpy(record + 1, values, sizeof(values));
        record[13] = (uint8_t)clampf(joints[i].temp_mos, 0.0f, 255.0f);
        record[14] = (uint8_t)clampf(joints[i].temp_coil, 0.0f, 255.0f);
        memcpy(&d[4 + NUM_JOINTS * 15 + i * 2], &age_ms, sizeof(age_ms));
    }
    __set_PRIMASK(irq);
    const uint32_t uid[] = {HAL_GetUIDw0(), HAL_GetUIDw1(), HAL_GetUIDw2()};
    uint32_t identity = 2166136261UL;
    const uint8_t *bytes = (const uint8_t *)uid;
    for (uint32_t i = 0; i < sizeof(uid); i++) {
        identity = (identity ^ bytes[i]) * 16777619UL;
    }
    memcpy(&d[sizeof(d) - sizeof(identity)], &identity, sizeof(identity));
    uart_send_frame(RSP_TIMED_STATE, d, sizeof(d));
}

/* Caller excludes TIM3 while replacing targets from the USART thread. */
static void guarded_hold(uint32_t i, uint32_t now)
{
    float hold = recent_can(i, now) ? joints[i].raw_pos_rad : joints[i].ref_pos_rad;
    joints[i].target_pos_rad = hold;
    joints[i].target_pos_deg = rad2deg(hold);
    joints[i].ref_pos_rad = hold;
    joints[i].ref_vel_rads = 0.0f;
    joints[i].ref_acc_rads2 = 0.0f;
    guarded_mask &= (uint8_t)~(1U << i);
}

static uint8_t guarded_axis_ready(uint32_t i, uint32_t now)
{
    return recent_can(i, now) && joints[i].state <= 1U
           && joints[i].temp_mos < TEMP_PROTECT_LIMIT && joints[i].temp_coil < TEMP_PROTECT_LIMIT;
}

static uint8_t guarded_angle_valid(uint32_t i, float angle)
{
    return isfinite(angle) && angle >= g_nvm_cfg.soft_min_deg[i] && angle <= g_nvm_cfg.soft_max_deg[i]
           && fabsf(deg2rad(angle)) <= motor[joint_to_motor[i]].tmp.PMAX;
}

static uint8_t guarded_position(const uint8_t *data, uint8_t len)
{
    if (len != 1 + NUM_JOINTS * sizeof(float) || !data[0] || (data[0] & 0x80U)) return 0;
    float angles[NUM_JOINTS];
    memcpy(angles, data + 1, sizeof(angles));
    uint32_t irq = __get_PRIMASK();
    __disable_irq();
    uint32_t now = HAL_GetTick();
    for (uint32_t i = 0; i < NUM_JOINTS; i++) {
        if (!(data[0] & (1U << i))) continue;
        if (!guarded_axis_ready(i, now) || !joints[i].enabled || joints[i].state != 1U
                || !guarded_angle_valid(i, angles[i])) {
            __set_PRIMASK(irq);
            return 0;
        }
    }
    g_alg_params.flags &= (uint8_t)~ALG_FLAG_FREEDRIVE;
    for (uint32_t i = 0; i < NUM_JOINTS; i++) {
        if (!(data[0] & (1U << i))) continue;
        arm_sync_traj_cancel_joint(&g_sync_traj, i);
        joints[i].target_pos_deg = angles[i];
        joints[i].target_pos_rad = deg2rad(angles[i]);
        guarded_position_ms[i] = now;
        guarded_mask |= (uint8_t)(1U << i);
    }
    __set_PRIMASK(irq);
    return 1;
}

/* ======================== 关节总线路由 ======================== */
/* 硬件分配：
 * CAN1 (FDCAN1, PD0/PD1): 电机 2, 5, 6, 7 (关节 1, 4, 5, 6)
 * CAN2 (FDCAN2, PB5/PB6): 电机 1, 3, 4 (关节 0, 2, 3)
 */
static inline FDCAN_HandleTypeDef *get_joint_can(uint32_t idx)
{
    if (idx == 0U || idx == 2U || idx == 3U) {
        return &hfdcan2;
    }
    return &hfdcan1;
}

/* ======================== 电机使能/失能 ======================== */

static uint8_t motor_enable_joint(uint32_t idx)
{
    if (idx >= NUM_JOINTS) return 0;
    motor_t *m = &motor[joint_to_motor[idx]];
    FDCAN_HandleTypeDef *hcan = get_joint_can(idx);

    dm_motor_disable(hcan, m);
    HAL_Delay(20);

    /* 设置 MIT 模式 (write_motor_data 自动路由至对应 CAN 接口) */
    write_motor_data(m->id, RID_CMODE, mit_mode, 0, 0, 0);
    HAL_Delay(20);

    if (dm_motor_enable(hcan, m) != 0U) {
        return 0;
    }

    /* 等待反馈确认使能 */
    uint32_t start = HAL_GetTick();
    while (HAL_GetTick() - start < 200U) {
        if (joints[idx].state == 1U) {
            joints[idx].enabled = 0U;
            float init_p = joints[idx].raw_pos_rad;
            joints[idx].actual_pos_rad = init_p;
            joints[idx].actual_pos_deg = rad2deg(init_p);
            /* 初始化目标位置、卡尔曼状态与闭环调节器为当前物理位置，实现无冲击平滑使能 */
            joints[idx].target_pos_rad = init_p;
            joints[idx].target_pos_deg = joints[idx].actual_pos_deg;
            joints[idx].ref_pos_rad    = init_p;
            joints[idx].ref_vel_rads   = 0.0f;
            arm_alg_reset_joint(&g_alg[idx], init_p, 0.0f, joints[idx].raw_tor_nm);
            __DMB();
            joints[idx].enabled = 1U;
            return 1;
        }
        HAL_Delay(2);
    }

    /* 即使超时也检查一次 */
    if (joints[idx].state == 1U) {
        joints[idx].enabled = 0U;
        float init_p = joints[idx].raw_pos_rad;
        joints[idx].actual_pos_rad = init_p;
        joints[idx].actual_pos_deg = rad2deg(init_p);
        joints[idx].target_pos_rad = init_p;
        joints[idx].target_pos_deg = joints[idx].actual_pos_deg;
        joints[idx].ref_pos_rad    = init_p;
        joints[idx].ref_vel_rads   = 0.0f;
        arm_alg_reset_joint(&g_alg[idx], init_p, 0.0f, joints[idx].raw_tor_nm);
        __DMB();
        joints[idx].enabled = 1U;
        return 1;
    }
    return 0;
}

static void motor_disable_joint(uint32_t idx)
{
    if (idx >= NUM_JOINTS) return;
    /* 先清除使能标志，防止 TIM3 中断继续下发控制帧 */
    uint32_t irq = __get_PRIMASK();
    __disable_irq();
    joints[idx].enabled = 0U;
    guarded_mask &= (uint8_t)~(1U << idx);
    __set_PRIMASK(irq);
    __DMB();

    motor_t *m = &motor[joint_to_motor[idx]];
    FDCAN_HandleTypeDef *hcan = get_joint_can(idx);

    /* 先发零扭矩 */
    m->ctrl.pos_set = 0.0f;
    m->ctrl.vel_set = 0.0f;
    m->ctrl.kp_set  = 0.0f;
    m->ctrl.kd_set  = 0.0f;
    m->ctrl.tor_set = 0.0f;
    mit_ctrl(hcan, m, m->id, 0, 0, 0, 0, 0);
    HAL_Delay(5);

    dm_motor_disable(hcan, m);
    joints[idx].state = 0U;
    joints[idx].actual_vel_rads = 0.0f;
    joints[idx].ref_vel_rads = 0.0f;
    g_alg[idx].kf.x_vel = 0.0f;
    g_alg[idx].grav_hold_rad = 0.0f;
    g_alg[idx].pos_trim_i_rad = 0.0f;
}

static void motor_disable_all(void)
{
    g_alg_params.flags &= (uint8_t)~ALG_FLAG_FREEDRIVE;
    arm_sync_traj_cancel_all(&g_sync_traj);
    for (uint32_t i = 0; i < NUM_JOINTS; i++) {
        motor_disable_joint(i);
    }
}

/* ======================== CAN 接收回调 ======================== */

static void process_fdcan_rx_fifo(FDCAN_HandleTypeDef *hfdcan)
{
    uint16_t rx_id = 0;
    uint8_t rx_can_data[64] = {0};

    /* 循环排空 FIFO0 中的全部待处理帧，防止高频并发反馈造成溢出丢帧 */
    while (HAL_FDCAN_GetRxFifoFillLevel(hfdcan, FDCAN_RX_FIFO0) > 0U) {
        uint8_t len = fdcanx_receive(hfdcan, &rx_id, rx_can_data);
        if (len == 0U) break;

        g_can_rx_count++;

        if (len == 8) {
            if (rx_can_data[2] == 0x33) {
                /* 寄存器读取回复 */
                for (uint32_t i = 0; i < NUM_JOINTS; i++) {
                    motor_t *m = &motor[joint_to_motor[i]];
                    if (rx_can_data[0] == (uint8_t)m->id) {
                        receive_motor_data(m, rx_can_data);
                        break;
                    }
                }
            } else {
                /* MIT 模式反馈帧：第0字节低4位为电机的 CAN ID */
                uint8_t dev_id = rx_can_data[0] & 0x0F;
                for (uint32_t i = 0; i < NUM_JOINTS; i++) {
                    motor_t *m = &motor[joint_to_motor[i]];
                    if (dev_id == m->id) {
                        dm_motor_fbdata(m, rx_can_data);
                        joints[i].raw_pos_rad  = m->para.pos;
                        joints[i].raw_vel_rads = m->para.vel;
                        joints[i].raw_tor_nm   = m->para.tor;
                        joints[i].temp_mos     = m->para.Tmos;
                        joints[i].temp_coil    = m->para.Tcoil;
                        joints[i].state        = m->para.state;
                        joints[i].fb_updated   = 1U;
                        g_feedback_count[i]++;
                        g_last_feedback_ms[i] = HAL_GetTick();
                        break;
                    }
                }
            }
        }
    }
}

void fdcan1_rx_callback(void)
{
    process_fdcan_rx_fifo(&hfdcan1);
}

void fdcan2_rx_callback(void)
{
    process_fdcan_rx_fifo(&hfdcan2);
}

/* ======================== 零锁硬件 FIFO 串口中断接收 ======================== */

void uart1_rx_irq_handler(void)
{
    uint32_t isr = USART1->ISR;
    while ((isr & USART_ISR_RXNE_RXFNE) != 0U) {
        uint8_t b = (uint8_t)(USART1->RDR & 0xFFU);
        uint16_t next = (uint16_t)((g_uart_rx_head + 1U) & (UART_RX_RING_SIZE - 1U));
        if (next != g_uart_rx_tail) {
            g_uart_rx_ring[g_uart_rx_head] = b;
            g_uart_rx_head = next;
        }
        isr = USART1->ISR;
    }
    if ((isr & (USART_ISR_ORE | USART_ISR_FE | USART_ISR_NE | USART_ISR_PE)) != 0U) {
        USART1->ICR = (USART_ICR_ORECF | USART_ICR_FECF | USART_ICR_NECF | USART_ICR_PECF);
    }
}

static inline uint8_t is_valid_pc_cmd(uint8_t c)
{
    switch (c) {
    case CMD_ENABLE_ONE:
    case CMD_DISABLE_ONE:
    case CMD_ENABLE_ALL:
    case CMD_DISABLE_ALL:
    case CMD_MIT_POS:
    case CMD_MIT_FULL:
    case CMD_POS_MODE:
    case CMD_SPD_MODE:
    case CMD_MIT_POS_BATCH:
    case CMD_SET_COMPLIANCE:
    case CMD_SET_CTRL_ALG:
    case CMD_SYNC_MOVE:
    case CMD_SET_SOFT_LIMITS:
    case CMD_SET_DYN_CALIB:
    case CMD_SAVE_ZERO:
    case CMD_CLEAR_ERR:
    case CMD_GUARD_POS:
    case CMD_GUARD_ENABLE:
    case CMD_GUARD_HOLD:
    case CMD_GUARD_ZERO:
    case CMD_QUERY_ALL:
    case CMD_SET_MODE:
    case CMD_QUERY_TIMED:
    case CMD_PING:
        return 1U;
    default:
        return 0U;
    }
}

/* ======================== 命令处理 ======================== */

static void process_command(uint8_t cmd, const uint8_t *data, uint8_t len)
{
    uint8_t idx;
    float fval;

    switch (cmd) {
    case CMD_QUERY_TIMED:
        if (len == 4U) send_timed_motor_state(data);
        break;

    case CMD_GUARD_POS:
        send_ack(cmd, guarded_position(data, len) ? 0U : 4U);
        break;

    case CMD_GUARD_ENABLE:
        if (len != 1U || data[0] >= NUM_JOINTS || !guarded_axis_ready(data[0], HAL_GetTick())
                || !guarded_angle_valid(data[0], rad2deg(joints[data[0]].raw_pos_rad))) {
            send_ack(cmd, 4U);
            break;
        }
        idx = data[0];
        if (!joints[idx].enabled || joints[idx].state != 1U) {
            g_alg_params.flags &= (uint8_t)~ALG_FLAG_FREEDRIVE;
            if (!motor_enable_joint(idx)) {
                motor_disable_joint(idx);
                send_ack(cmd, 4U);
                break;
            }
        }
        send_ack(cmd, 0U);
        break;

    case CMD_GUARD_HOLD: {
        if (len != 0U) { send_ack(cmd, 4U); break; }
        uint32_t irq = __get_PRIMASK();
        __disable_irq();
        uint32_t now = HAL_GetTick();
        for (uint32_t i = 0; i < NUM_JOINTS; i++) {
            if (guarded_mask & (1U << i)) guarded_hold(i, now);
        }
        __set_PRIMASK(irq);
        send_ack(cmd, 0U);
        break;
    }

    case CMD_PING:
        send_pong();
        break;

    case CMD_ENABLE_ONE:
        if (len < 1) { send_ack(cmd, 1); break; }
        idx = data[0];
        send_ack(cmd, motor_enable_joint(idx) ? 0 : 1);
        break;

    case CMD_DISABLE_ONE:
        if (len < 1) { send_ack(cmd, 1); break; }
        idx = data[0];
        motor_disable_joint(idx);
        send_ack(cmd, 0);
        break;

    case CMD_ENABLE_ALL: {
        uint8_t ok = 1;
        /* 上电 */
        power(GPIO_PIN_SET);
        HAL_Delay(500);
        for (uint32_t i = 0; i < NUM_JOINTS; i++) {
            if (!motor_enable_joint(i)) ok = 0;
        }
        send_ack(cmd, ok ? 0 : 1);
        break;
    }

    case CMD_DISABLE_ALL:
        motor_disable_all();
        send_ack(cmd, 0);
        break;

    case CMD_MIT_POS:
        /* 单轴位置(角度)设定 — 自动退出该轴同步轨迹与拖动模式，进入实时点动跟随 */
        if (len < 5) { send_ack(cmd, 1); break; }
        idx = data[0];
        if (idx >= NUM_JOINTS || !joints[idx].enabled) { send_ack(cmd, 1); break; }
        memcpy(&fval, &data[1], 4);
        if (!isfinite(fval)) { send_ack(cmd, 1); break; }
        g_alg_params.flags &= (uint8_t)~ALG_FLAG_FREEDRIVE;
        arm_sync_traj_cancel_joint(&g_sync_traj, idx);
        {
            float clamped_rad = arm_soft_limit_clamp_rad(idx, deg2rad(fval), joints[idx].actual_pos_rad,
                                                         &g_nvm_cfg, (g_alg_params.flags & ALG_FLAG_SOFT_LIMIT) != 0U);
            joints[idx].target_pos_rad = clamped_rad;
            joints[idx].target_pos_deg = rad2deg(clamped_rad);
            g_alg[idx].hold_locked     = 0U;
        }
        send_ack(cmd, 0);
        break;

    case CMD_MIT_POS_BATCH:
        /* 全关节批量位置(角度)设定 (用于 IK 实时连续拖拽流): 7 × 4 = 28 字节 */
        if (len < NUM_JOINTS * 4) { send_ack(cmd, 1); break; }
        g_alg_params.flags &= (uint8_t)~ALG_FLAG_FREEDRIVE;
        arm_sync_traj_cancel_all(&g_sync_traj);
        for (uint32_t i = 0; i < NUM_JOINTS; i++) {
            if (joints[i].enabled) {
                memcpy(&fval, &data[i * 4], 4);
                if (isfinite(fval)) {
                    float clamped_rad = arm_soft_limit_clamp_rad(i, deg2rad(fval), joints[i].actual_pos_rad,
                                                                 &g_nvm_cfg, (g_alg_params.flags & ALG_FLAG_SOFT_LIMIT) != 0U);
                    joints[i].target_pos_rad = clamped_rad;
                    joints[i].target_pos_deg = rad2deg(clamped_rad);
                    g_alg[i].hold_locked     = 0U;
                }
            }
        }
        send_ack(cmd, 0);
        break;

    case CMD_SYNC_MOVE:
        /* 7 轴等时同步五次 S 曲线运动: [duration_s(4B)][deg_J1..J7(28B)] = 32 字节 */
        if (len < 32) { send_ack(cmd, 1); break; }
        {
            float req_dur = 0.0f;
            memcpy(&req_dur, &data[0], 4);
            float cur_p[NUM_JOINTS], cur_v[NUM_JOINTS], cur_a[NUM_JOINTS];
            float goal_r[NUM_JOINTS], vm[NUM_JOINTS], am[NUM_JOINTS];
            uint8_t en_mask = 0U;

            for (uint32_t i = 0; i < NUM_JOINTS; i++) {
                float deg_i = 0.0f;
                memcpy(&deg_i, &data[4 + i * 4], 4);
                if (!isfinite(deg_i)) { send_ack(cmd, 1); return; }
                goal_r[i] = arm_soft_limit_clamp_rad(i, deg2rad(deg_i), joints[i].actual_pos_rad,
                                                     &g_nvm_cfg, (g_alg_params.flags & ALG_FLAG_SOFT_LIMIT) != 0U);
                vm[i] = joints[i].max_vel;
                am[i] = joints[i].max_acc;
            }

            g_alg_params.flags &= (uint8_t)~ALG_FLAG_FREEDRIVE;
            __disable_irq();
            const uint8_t prev_sync_mask = g_sync_traj.active_mask;
            for (uint32_t i = 0; i < NUM_JOINTS; i++) {
                float rp = joints[i].ref_pos_rad;
                float rv = joints[i].ref_vel_rads;
                float ra = joints[i].ref_acc_rads2;
                /* 静止起步时将规划起点贴合当前真实位置 (±2.0° 以内)，消除起步空程延迟同时保证力矩平滑 */
                if (!(prev_sync_mask & (1U << i)) && fabsf(rv) < 0.03f && g_alg[i].kf.initialized) {
                    const float p_act = joints[i].actual_pos_rad;
                    rp = clampf(rp, p_act - 0.035f, p_act + 0.035f);
                    joints[i].ref_pos_rad = rp;
                    rv = 0.0f;
                    ra = 0.0f;
                }
                cur_p[i] = rp;
                cur_v[i] = rv;
                cur_a[i] = ra;
                if (joints[i].enabled) {
                    en_mask |= (uint8_t)(1U << i);
                    joints[i].target_pos_rad = goal_r[i];
                    joints[i].target_pos_deg = rad2deg(goal_r[i]);
                    g_alg[i].hold_locked     = 0U;
                }
            }
            arm_sync_traj_plan(&g_sync_traj, en_mask, cur_p, cur_v, cur_a, goal_r, vm, am, req_dur);
            __enable_irq();
            /* 若有使能电机接收成功返回 0 (OK)，全臂未使能则返回 1 (NACK 提醒使能) */
            send_ack(cmd, (en_mask != 0U) ? 0U : 1U);
        }
        break;

    case CMD_SET_SOFT_LIMITS:
        /* 设置 7 轴关节软限位并持久化: 7 × [min_x10(2B int16)][max_x10(2B int16)] = 28 字节 */
        if (len < 28) { send_ack(cmd, 1); break; }
        {
            for (uint32_t i = 0; i < NUM_JOINTS; i++) {
                int16_t mn10 = 0, mx10 = 0;
                memcpy(&mn10, &data[i * 4], 2);
                memcpy(&mx10, &data[i * 4 + 2], 2);
                float mn_d = (float)mn10 * 0.1f;
                float mx_d = (float)mx10 * 0.1f;
                if (mn_d < mx_d - 5.0f && mn_d >= -360.0f && mx_d <= 360.0f) {
                    g_nvm_cfg.soft_min_deg[i] = mn_d;
                    g_nvm_cfg.soft_max_deg[i] = mx_d;
                }
            }
            uint8_t save_err = arm_nvm_save_to_flash(&g_nvm_cfg);
            send_ack(cmd, save_err);
        }
        break;

    case CMD_SET_DYN_CALIB:
        /* 3D 动力学零位与极性标定:
         * sub=0x01: 记录当前全臂下垂实测位置为 URDF 零偏并写入 Flash
         * sub=0x02: 写入极性数组 dir[7] + 零偏 zero_deg[7] 并保存至 Flash
         * sub=0x03: 查询当前 Flash 标定与软限位配置 */
        if (len < 1) { send_ack(cmd, 1); break; }
        {
            uint8_t sub = data[0];
            if (sub == 0x01U) {
                for (uint32_t i = 0; i < NUM_JOINTS; i++) {
                    g_nvm_cfg.zero_offset_rad[i] = joints[i].actual_pos_rad;
                }
                g_nvm_cfg.calibrated = 1U;
                uint8_t err = arm_nvm_save_to_flash(&g_nvm_cfg);
                send_dyn_calib_state();
                send_ack(cmd, err);
            } else if (sub == 0x02U && len >= 36U) {
                for (uint32_t i = 0; i < NUM_JOINTS; i++) {
                    int8_t s = (int8_t)data[1 + i];
                    g_nvm_cfg.dir_sign[i] = (s < 0) ? -1 : 1;
                    float z_deg = 0.0f;
                    memcpy(&z_deg, &data[8 + i * 4], 4);
                    if (isfinite(z_deg) && fabsf(z_deg) < 720.0f) {
                        g_nvm_cfg.zero_offset_rad[i] = deg2rad(z_deg);
                    }
                }
                g_nvm_cfg.calibrated = 1U;
                uint8_t err = arm_nvm_save_to_flash(&g_nvm_cfg);
                send_dyn_calib_state();
                send_ack(cmd, err);
            } else if (sub == 0x03U) {
                send_dyn_calib_state();
                send_ack(cmd, 0);
            } else {
                send_ack(cmd, 1);
            }
        }
        break;

    case CMD_SET_COMPLIANCE:
        /* 设置柔顺刚度与阻尼: [idx(1B)][kp(4B)][kd(4B)][max_vel(4B)] = 13 字节 */
        if (len < 13) { send_ack(cmd, 1); break; }
        idx = data[0];
        {
            float kp, kd, max_vel;
            memcpy(&kp, &data[1], 4);
            memcpy(&kd, &data[5], 4);
            memcpy(&max_vel, &data[9], 4);
            if (idx == 0xFF) {
                for (uint32_t i = 0; i < NUM_JOINTS; i++) {
                    joints[i].kp = kp;
                    joints[i].kd = kd;
                    joints[i].max_vel = max_vel;
                }
                send_ack(cmd, 0);
            } else if (idx < NUM_JOINTS) {
                joints[idx].kp = kp;
                joints[idx].kd = kd;
                joints[idx].max_vel = max_vel;
                send_ack(cmd, 0);
            } else {
                send_ack(cmd, 1);
            }
        }
        break;

    case CMD_SET_CTRL_ALG:
        /* 设置高级控制算法参数: [flags(1B)][grav_scale(4B)][fb_ki(4B)][kf_r_scale(4B)][anti_rebound(4B)][shoulder_boost(可选4B)] */
        if (len < 17) { send_ack(cmd, 1); break; }
        {
            uint8_t flags = data[0];
            float g_scale, fb_ki, kf_r, ar_gain;
            float sh_boost = g_alg_params.shoulder_boost;
            memcpy(&g_scale, &data[1], 4);
            memcpy(&fb_ki,   &data[5], 4);
            memcpy(&kf_r,    &data[9], 4);
            memcpy(&ar_gain, &data[13], 4);
            if (len >= 21) {
                memcpy(&sh_boost, &data[17], 4);
            }
            if (!isfinite(g_scale) || !isfinite(fb_ki) || !isfinite(kf_r) ||
                !isfinite(ar_gain) || !isfinite(sh_boost)) {
                send_ack(cmd, 1);
                break;
            }
            g_alg_params.flags             = flags;
            g_alg_params.grav_scale        = clampf(g_scale,  0.0f, 2.5f);
            g_alg_params.fb_ki             = clampf(fb_ki,    0.0f, 5.0f);
            g_alg_params.kf_r_scale        = clampf(kf_r,     0.2f, 5.0f);
            g_alg_params.anti_rebound_gain = clampf(ar_gain,  1.0f, 3.0f);
            g_alg_params.shoulder_boost    = clampf(sh_boost, 0.5f, 3.0f);
            send_ack(cmd, 0);
        }
        break;

    case CMD_MIT_FULL:
        /* MIT 全参数控制 (高级) */
        if (len < 21) { send_ack(cmd, 1); break; }
        idx = data[0];
        if (idx >= NUM_JOINTS || !joints[idx].enabled) { send_ack(cmd, 1); break; }
        {
            motor_t *m = &motor[joint_to_motor[idx]];
            float pos, vel, kp, kd, tor;
            memcpy(&pos, &data[1], 4);
            memcpy(&vel, &data[5], 4);
            memcpy(&kp, &data[9], 4);
            memcpy(&kd, &data[13], 4);
            memcpy(&tor, &data[17], 4);
            mit_ctrl(get_joint_can(idx), m, m->id, pos, vel, kp, kd, tor);
        }
        send_ack(cmd, 0);
        break;

    case CMD_POS_MODE:
        if (len < 9) { send_ack(cmd, 1); break; }
        idx = data[0];
        if (idx >= NUM_JOINTS) { send_ack(cmd, 1); break; }
        {
            float pos, vel;
            memcpy(&pos, &data[1], 4);
            memcpy(&vel, &data[5], 4);
            motor_t *m = &motor[joint_to_motor[idx]];
            pos_ctrl(get_joint_can(idx), m->id, pos, vel);
        }
        send_ack(cmd, 0);
        break;

    case CMD_SPD_MODE:
        if (len < 5) { send_ack(cmd, 1); break; }
        idx = data[0];
        if (idx >= NUM_JOINTS) { send_ack(cmd, 1); break; }
        {
            float vel;
            memcpy(&vel, &data[1], 4);
            motor_t *m = &motor[joint_to_motor[idx]];
            spd_ctrl(get_joint_can(idx), m->id, vel);
        }
        send_ack(cmd, 0);
        break;

    case CMD_GUARD_ZERO:
        if (len != 1U || data[0] >= NUM_JOINTS || !guarded_axis_ready(data[0], HAL_GetTick())
                || joints[data[0]].enabled || joints[data[0]].state != 0U
                || fabsf(joints[data[0]].raw_vel_rads) > GUARDED_STILL_RADS) {
            send_ack(cmd, 4U);
            break;
        }
        /* The same motor command and acknowledgement path as legacy save-zero. */
        __attribute__((fallthrough));
    case CMD_SAVE_ZERO:
        if (len < 1) { send_ack(cmd, 1); break; }
        idx = data[0];
        if (idx >= NUM_JOINTS) { send_ack(cmd, 1); break; }
        {
            uint8_t was_en = joints[idx].enabled;
            joints[idx].enabled = 0U;
            motor_t *m = &motor[joint_to_motor[idx]];
            save_pos_zero(get_joint_can(idx), m->id, MIT_MODE);
            joints[idx].raw_pos_rad    = 0.0f;
            joints[idx].actual_pos_rad = 0.0f;
            joints[idx].actual_pos_deg = 0.0f;
            joints[idx].target_pos_rad = 0.0f;
            joints[idx].target_pos_deg = 0.0f;
            joints[idx].ref_pos_rad    = 0.0f;
            joints[idx].ref_vel_rads   = 0.0f;
            arm_alg_reset_joint(&g_alg[idx], 0.0f, 0.0f, 0.0f);
            __DMB();
            joints[idx].enabled = was_en;
        }
        send_ack(cmd, 0);
        break;

    case CMD_CLEAR_ERR:
        if (len < 1) { send_ack(cmd, 1); break; }
        idx = data[0];
        if (idx >= NUM_JOINTS) { send_ack(cmd, 1); break; }
        dm_motor_clear_err(get_joint_can(idx), &motor[joint_to_motor[idx]]);
        send_ack(cmd, 0);
        break;

    case CMD_QUERY_ALL:
        send_all_motor_state(HAL_GetTick());
        break;

    case CMD_SET_MODE:
        if (len < 2) { send_ack(cmd, 1); break; }
        idx = data[0];
        if (idx >= NUM_JOINTS) { send_ack(cmd, 1); break; }
        motor[joint_to_motor[idx]].ctrl.mode = (mode_e)data[1];
        send_ack(cmd, 0);
        break;

    default:
        send_ack(cmd, 1);
        break;
    }
}

/* 从 512B 无锁环形缓冲区按序解析并执行全部到达指令；超过 15ms 断帧自动复位状态机防吞包 */
static void poll_uart_commands(uint32_t now_ms)
{
    if (rx_state != RX_WAIT_HEAD1 && (now_ms - rx_last_byte_ms) > 15U) {
        rx_state = RX_WAIT_HEAD1;
    }

    while (g_uart_rx_tail != g_uart_rx_head) {
        uint8_t byte = g_uart_rx_ring[g_uart_rx_tail];
        g_uart_rx_tail = (uint16_t)((g_uart_rx_tail + 1U) & (UART_RX_RING_SIZE - 1U));
        rx_last_byte_ms = now_ms;

        switch (rx_state) {
        case RX_WAIT_HEAD1:
            if (byte == PROTO_HEAD1) rx_state = RX_WAIT_HEAD2;
            break;
        case RX_WAIT_HEAD2:
            if (byte == PROTO_HEAD2) rx_state = RX_WAIT_CMD;
            else if (byte != PROTO_HEAD1) rx_state = RX_WAIT_HEAD1;
            break;
        case RX_WAIT_CMD:
            if (is_valid_pc_cmd(byte)) {
                rx_cmd = byte;
                rx_chk = byte;
                rx_state = RX_WAIT_LEN;
            } else {
                rx_state = (byte == PROTO_HEAD1) ? RX_WAIT_HEAD2 : RX_WAIT_HEAD1;
            }
            break;
        case RX_WAIT_LEN:
            if (byte <= PROTO_MAX_DATA) {
                rx_len = byte;
                rx_chk ^= byte;
                rx_data_idx = 0U;
                rx_state = (rx_len > 0U) ? RX_WAIT_DATA : RX_WAIT_CHKSUM;
            } else {
                rx_state = (byte == PROTO_HEAD1) ? RX_WAIT_HEAD2 : RX_WAIT_HEAD1;
            }
            break;
        case RX_WAIT_DATA:
            rx_data[rx_data_idx++] = byte;
            rx_chk ^= byte;
            if (rx_data_idx >= rx_len) {
                rx_state = RX_WAIT_CHKSUM;
            }
            break;
        case RX_WAIT_CHKSUM:
            rx_state = RX_WAIT_HEAD1;
            if (byte == rx_chk) {
                g_last_uart_rx_ms = now_ms;
                process_command(rx_cmd, rx_data, rx_len);
            }
            break;
        }
    }
}

/* ======================== TIM 定时回调 ======================== */
/* TIM3: 2ms 控制循环 | TIM4: 50ms 状态上报 */

static volatile uint8_t g_send_state_flag = 0;

void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *htim)
{
    if (htim == &htim3) {
        /* ---- 2ms (500Hz) 无漂移卡尔曼状态融合 + 自适应防回弹闭环控制循环 ---- */
        const float dt = 0.002f;
        uint32_t now = HAL_GetTick();
        for (uint32_t i = 0; i < NUM_JOINTS; i++) {
            if ((guarded_mask & (1U << i)) && (now - guarded_position_ms[i] >= GUARDED_LEASE_MS
                    || !guarded_axis_ready(i, now) || joints[i].state != 1U)) {
                guarded_hold(i, now);
            }
        }

        /* 第一阶段：仅在收到真实 CAN 反馈帧时推进卡尔曼更新，超时无反馈立即归零速度防漂移 */
        float q_act_vec[NUM_JOINTS];
        for (uint32_t i = 0; i < NUM_JOINTS; i++) {
            arm_alg_kf_tick_2ms(&g_alg[i]);
            if (joints[i].fb_updated) {
                joints[i].fb_updated = 0U;
                arm_alg_kf_update_on_can(&g_alg[i],
                                         joints[i].raw_pos_rad,
                                         joints[i].raw_vel_rads,
                                         joints[i].raw_tor_nm,
                                         &g_alg_params);
            }
            if (g_alg[i].kf.initialized) {
                joints[i].actual_pos_rad  = g_alg[i].kf.x_pos;
                joints[i].actual_pos_deg  = rad2deg(g_alg[i].kf.x_pos);
                joints[i].actual_vel_rads = g_alg[i].kf.x_vel;
                joints[i].actual_tor_nm   = g_alg[i].kf.x_tor;
            }
            q_act_vec[i] = joints[i].actual_pos_rad;
        }

        /* 第二阶段：全臂 7 轴三维空间耦合重力矩实时解算 (< 8us) + 7 轴等时同步五次 S 曲线步进 */
        float model_grav_nm[NUM_JOINTS] = {0};
        if (g_nvm_cfg.calibrated && (g_alg_params.flags & ALG_FLAG_RNEA_3D_FF)) {
            arm_dyn_compute_gravity_motor(q_act_vec, &g_nvm_cfg, model_grav_nm);
        }

        const uint8_t sync_mask_now = g_sync_traj.active_mask;
        if (sync_mask_now != 0U && !(g_alg_params.flags & ALG_FLAG_FREEDRIVE)) {
            float rp[NUM_JOINTS], rv[NUM_JOINTS], ra[NUM_JOINTS];
            for (uint32_t i = 0; i < NUM_JOINTS; i++) {
                rp[i] = joints[i].ref_pos_rad;
                rv[i] = joints[i].ref_vel_rads;
                ra[i] = joints[i].ref_acc_rads2;
            }
            arm_sync_traj_step_2ms(&g_sync_traj, dt, rp, rv, ra);
            for (uint32_t i = 0; i < NUM_JOINTS; i++) {
                if (sync_mask_now & (1U << i)) {
                    joints[i].ref_pos_rad   = rp[i];
                    joints[i].ref_vel_rads  = rv[i];
                    joints[i].ref_acc_rads2 = ra[i];
                }
            }
        } else if (g_alg_params.flags & ALG_FLAG_FREEDRIVE) {
            arm_sync_traj_cancel_all(&g_sync_traj);
        }

        /* 第三阶段：使能关节执行闭环防回弹控制或零力拖动示教控制 */
        for (uint32_t i = 0; i < NUM_JOINTS; i++) {
            if (!joints[i].enabled) {
                joints[i].ref_acc_rads2 = 0.0f;
                continue;
            }

            motor_t *m = &motor[joint_to_motor[i]];

            /* 温度保护检查 */
            if (joints[i].temp_mos >= TEMP_PROTECT_LIMIT ||
                joints[i].temp_coil >= TEMP_PROTECT_LIMIT) {
                motor_disable_joint(i);
                continue;
            }

            float target_rad = joints[i].target_pos_rad;
            float ref_pos    = joints[i].ref_pos_rad;
            float ref_vel    = joints[i].ref_vel_rads;
            float p_send = 0.0f, v_send = 0.0f, kp_send = 0.0f, kd_send = 0.0f, tor_ff = 0.0f;

            arm_alg_step_joint(i,
                               &g_alg[i],
                               &g_alg_params,
                               (sync_mask_now & (1U << i)) != 0U,
                               g_nvm_cfg.calibrated,
                               model_grav_nm[i],
                               deg2rad(g_nvm_cfg.soft_min_deg[i]),
                               deg2rad(g_nvm_cfg.soft_max_deg[i]),
                               &target_rad,
                               &ref_pos,
                               &ref_vel,
                               joints[i].ref_acc_rads2,
                               joints[i].kp,
                               joints[i].kd,
                               joints[i].max_vel,
                               joints[i].max_acc,
                               m->tmp.PMAX,
                               m->tmp.VMAX,
                               dt,
                               &p_send,
                               &v_send,
                               &kp_send,
                               &kd_send,
                               &tor_ff);

            joints[i].target_pos_rad = target_rad;
            joints[i].target_pos_deg = rad2deg(target_rad);
            joints[i].ref_pos_rad    = ref_pos;
            joints[i].ref_vel_rads   = ref_vel;
            if (!(sync_mask_now & (1U << i))) {
                joints[i].ref_acc_rads2 = 0.0f;
            }

            mit_ctrl(get_joint_can(i), m, m->id,
                     p_send,
                     v_send,
                     kp_send,
                     kd_send,
                     tor_ff);
        }
    }
    else if (htim == &htim4) {
        /* ---- 50ms 状态上报标志 ---- */
        g_send_state_flag = 1U;
    }
}

/* ======================== 主程序入口 ======================== */

int main(void)
{
    HAL_Init();
    SystemClock_Config();
    MX_GPIO_Init();
    MX_SPI1_Init();
    MX_FDCAN1_Init();
    MX_FDCAN2_Init();
    MX_USART1_UART_Init();
    MX_TIM3_Init();
    MX_TIM4_Init();

    /* ---- 初始化板载 ST7789 LCD 实时状态监控屏 ---- */
    arm_lcd_ui_init();

    /* ---- 电机供电使能 (PC13 + PC14 同时使能) ---- */
    power(GPIO_PIN_SET);
    HAL_Delay(500);

    /* ---- CAN 总线初始化 (CAN1 与 CAN2 均配置为 1 Mbps 经典 CAN) ---- */
    bsp_fdcan_set_baud(&hfdcan1, CAN_CLASS, CAN_BR_1M);
    bsp_fdcan_set_baud(&hfdcan2, CAN_CLASS, CAN_BR_1M);
    bsp_can_init();

    /* ---- 初始化 7 个电机参数、Flash 标定配置与高级控制算法状态 ---- */
    dm_motor_init();
    arm_nvm_init_and_load(&g_nvm_cfg);
    arm_sync_traj_init(&g_sync_traj);
    arm_alg_init_all(g_alg, &g_alg_params);
    for (uint32_t i = 0; i < NUM_JOINTS; i++) {
        motor_t *m = &motor[joint_to_motor[i]];
        m->id        = (uint16_t)(i + 1);          /* CAN ID: 0x01 ~ 0x07 */
        m->mst_id    = MASTER_ID_COMMON;            /* Master ID: 0x00 统一 */
        m->ctrl.mode = mit_mode;
        m->tmp.read_flag = 1U;                      /* 允许解析电机回传寄存器参数 */
        m->tmp.PMAX  = DEFAULT_PMAX;
        m->tmp.VMAX  = DEFAULT_VMAX;
        m->tmp.TMAX  = DEFAULT_TMAX;

        /* 初始化关节状态 (默认采用柔顺阻抗控制参数) */
        joints[i].target_pos_deg = 0.0f;
        joints[i].target_pos_rad = 0.0f;
        joints[i].ref_pos_rad    = 0.0f;
        joints[i].ref_vel_rads   = 0.0f;
        joints[i].kp             = MIT_KP_COMPLIANT;
        joints[i].kd             = MIT_KD_COMPLIANT;
        joints[i].max_vel        = MIT_MAX_VEL_DEFAULT;
        joints[i].max_acc        = MIT_MAX_ACC_DEFAULT;
        joints[i].enabled        = 0U;
        joints[i].state          = 0U;
    }

    /* 自动读取各型号电机 (DM8009/4340/4310) 内部真实的 PMAX / VMAX / TMAX 映射量程并刷新初始位置 */
    for (uint32_t i = 0; i < NUM_JOINTS; i++) {
        uint16_t id = (uint16_t)(i + 1);
        read_motor_data(id, RID_PMAX);
        HAL_Delay(2);
        read_motor_data(id, RID_VMAX);
        HAL_Delay(2);
        read_motor_data(id, RID_TMAX);
        HAL_Delay(2);
        read_motor_ctrl_fbdata(id);
        HAL_Delay(2);
    }
    /* 安全边界保护：防止异常寄存器值污染量程 */
    for (uint32_t i = 0; i < NUM_JOINTS; i++) {
        motor_t *m = &motor[joint_to_motor[i]];
        if (!(m->tmp.PMAX >= 0.5f && m->tmp.PMAX <= 100.0f)) m->tmp.PMAX = DEFAULT_PMAX;
        if (!(m->tmp.VMAX >= 0.5f && m->tmp.VMAX <= 200.0f)) m->tmp.VMAX = DEFAULT_VMAX;
        if (!(m->tmp.TMAX >= 0.5f && m->tmp.TMAX <= 200.0f)) m->tmp.TMAX = DEFAULT_TMAX;
    }

    /* ---- 启动 USART1 硬件 8 字节 FIFO 非空接收中断 (零 HAL 锁开销) ---- */
    USART1->ICR = (USART_ICR_ORECF | USART_ICR_FECF | USART_ICR_NECF | USART_ICR_PECF);
    SET_BIT(USART1->CR3, USART_CR3_EIE);
    SET_BIT(USART1->CR1, USART_CR1_RXNEIE_RXFNEIE);

    /* ---- 启动 TIM3: 2ms 控制周期 ----
     * 默认配置 Prescaler=239, Period=999 → 1ms，
     * 改 Period 为 1999 → 2ms */
    __HAL_TIM_SET_AUTORELOAD(&htim3, 2000 - 1);
    HAL_TIM_Base_Start_IT(&htim3);

    /* ---- 启动 TIM4: 50ms 状态上报周期 ----
     * 默认配置同 TIM3，改 Period 为 49999 → 50ms */
    __HAL_TIM_SET_AUTORELOAD(&htim4, 50000 - 1);
    HAL_TIM_Base_Start_IT(&htim4);

    /* ======================== 主循环 ======================== */
    while (1) {
        uint32_t now_ms = HAL_GetTick();

        /* ---- 优先排空并按序处理环形队列中的全部串口命令 (绝不漏掉连续动作指令) ---- */
        poll_uart_commands(now_ms);

        /* ---- 定时状态上报与失能关节无力矩位置轮询 ---- */
        if (g_send_state_flag) {
            g_send_state_flag = 0U;
            for (uint32_t i = 0; i < NUM_JOINTS; i++) {
                if (!joints[i].enabled) {
                    read_motor_ctrl_fbdata((uint16_t)(i + 1));
                }
            }
            send_all_motor_state(now_ms);
            poll_uart_commands(HAL_GetTick());
        }

        /* ---- 板载 LCD 实时状态仪表盘刷新与 PA15 按键交互 ---- */
        {
            arm_lcd_snapshot_t snap;
            for (uint32_t i = 0; i < NUM_JOINTS; i++) {
                snap.state[i]      = joints[i].state;
                snap.enabled[i]    = joints[i].enabled;
                snap.can_online[i] = (g_feedback_count[i] > 0U && (now_ms - g_last_feedback_ms[i] <= 600U)) ? 1U : 0U;
                snap.actual_deg[i] = joints[i].actual_pos_deg;
                snap.target_deg[i] = joints[i].target_pos_deg;
                snap.actual_tor[i] = joints[i].actual_tor_nm;
                snap.temp_mos[i]   = joints[i].temp_mos;
                snap.temp_coil[i]  = joints[i].temp_coil;
            }
            snap.kp_base         = joints[0].kp;
            snap.kd_base         = joints[0].kd;
            snap.max_vel         = joints[0].max_vel;
            snap.max_acc         = joints[0].max_acc;
            snap.can_rx_count    = g_can_rx_count;
            snap.motor_tx_errors = g_motor_tx_errors;
            snap.pc_linked       = (g_last_uart_rx_ms > 0U && (now_ms - g_last_uart_rx_ms <= 5000U)) ? 1U : 0U;
            snap.dyn_calibrated  = g_nvm_cfg.calibrated;
            snap.sync_moving     = (g_sync_traj.active_mask != 0U) ? 1U : 0U;
            snap.alg             = g_alg_params;

            if (arm_lcd_ui_tick(now_ms, &snap) == ARM_LCD_ACT_ESTOP) {
                g_alg_params.flags &= (uint8_t)~ALG_FLAG_FREEDRIVE;
                arm_sync_traj_cancel_all(&g_sync_traj);
                motor_disable_all();
            }
        }
    }
}

/**
  * @brief  系统错误处理
  */
void Error_Handler(void)
{
    __disable_irq();
    while (1) {
    }
}
