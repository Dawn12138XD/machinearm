/**
  ******************************************************************************
  * @file    dm_motor_ctrl.c
  * @brief   达妙电机控制及寄存器读写实现
  ******************************************************************************
  */
#include "dm_motor_drv.h"
#include "dm_motor_ctrl.h"
#include "string.h"
#include "stdbool.h"

motor_t motor[num];

/**
  * @brief  电机参数结构体初始化
  * @note   配置 Motor1 默认参数（与达妙调试助手配置完全对齐）：
  *         CAN ID = 0x01, Master ID = 0x01
  *         控制模式 = MIT 模式
  *         PMAX = 12.5, VMAX = 30.0, TMAX = 10.0
  *         目标低速 = 0.5 rad/s, 阻尼系数 Kd = 1.0
  */
void dm_motor_init(void)
{
    for (int i = 0; i < num; i++)
    {
        memset(&motor[i], 0, sizeof(motor_t));
    }

    // 设置 Motor1 的参数
    motor[Motor1].id = 0x01;
    motor[Motor1].mst_id = 0x01;
    motor[Motor1].tmp.read_flag = 1;
    motor[Motor1].ctrl.mode = mit_mode;
    motor[Motor1].ctrl.pos_set = 0.0f;
    motor[Motor1].ctrl.vel_set = 0.5f;   /* 匀速低速旋转目标 (rad/s) */
    motor[Motor1].ctrl.tor_set = 0.0f;
    motor[Motor1].ctrl.cur_set = 0.0f;
    motor[Motor1].ctrl.kp_set = 0.0f;    /* 速度控制时 Kp 为 0 */
    motor[Motor1].ctrl.kd_set = 1.0f;    /* 速度阻尼系数 Kd */

    /* 映射参数（与电机调试工具完全对应） */
    motor[Motor1].tmp.PMAX = 12.5f;
    motor[Motor1].tmp.VMAX = 30.0f;
    motor[Motor1].tmp.TMAX = 10.0f;
}

/**
  * @brief  读取电机的寄存器参数
  * @param  motor 电机结构体指针
  */
void read_all_motor_data(motor_t *motor_ptr)
{
    switch (motor_ptr->tmp.read_flag)
    {
        case 1:  read_motor_data(motor_ptr->id, RID_UV_VALUE);  break;
        case 2:  read_motor_data(motor_ptr->id, RID_KT_VALUE);  break;
        case 3:  read_motor_data(motor_ptr->id, RID_OT_VALUE);  break;
        case 4:  read_motor_data(motor_ptr->id, RID_OC_VALUE);  break;
        case 5:  read_motor_data(motor_ptr->id, RID_ACC);       break;
        case 6:  read_motor_data(motor_ptr->id, RID_DEC);       break;
        case 7:  read_motor_data(motor_ptr->id, RID_MAX_SPD);   break;
        case 8:  read_motor_data(motor_ptr->id, RID_MST_ID);    break;
        case 9:  read_motor_data(motor_ptr->id, RID_ESC_ID);    break;
        case 10: read_motor_data(motor_ptr->id, RID_TIMEOUT);   break;
        case 11: read_motor_data(motor_ptr->id, RID_CMODE);     break;
        case 12: read_motor_data(motor_ptr->id, RID_DAMP);      break;
        case 13: read_motor_data(motor_ptr->id, RID_INERTIA);   break;
        case 14: read_motor_data(motor_ptr->id, RID_HW_VER);    break;
        case 15: read_motor_data(motor_ptr->id, RID_SW_VER);    break;
        case 16: read_motor_data(motor_ptr->id, RID_SN);        break;
        case 17: read_motor_data(motor_ptr->id, RID_NPP);       break;
        case 18: read_motor_data(motor_ptr->id, RID_RS);        break;
        case 19: read_motor_data(motor_ptr->id, RID_LS);        break;
        case 20: read_motor_data(motor_ptr->id, RID_FLUX);      break;
        case 21: read_motor_data(motor_ptr->id, RID_GR);        break;
        case 22: read_motor_data(motor_ptr->id, RID_PMAX);      break;
        case 23: read_motor_data(motor_ptr->id, RID_VMAX);      break;
        case 24: read_motor_data(motor_ptr->id, RID_TMAX);      break;
        case 25: read_motor_data(motor_ptr->id, RID_I_BW);      break;
        case 26: read_motor_data(motor_ptr->id, RID_KP_ASR);    break;
        case 27: read_motor_data(motor_ptr->id, RID_KI_ASR);    break;
        case 28: read_motor_data(motor_ptr->id, RID_KP_APR);    break;
        case 29: read_motor_data(motor_ptr->id, RID_KI_APR);    break;
        case 30: read_motor_data(motor_ptr->id, RID_OV_VALUE);  break;
        case 31: read_motor_data(motor_ptr->id, RID_GREF);      break;
        case 32: read_motor_data(motor_ptr->id, RID_DETA);      break;
        case 33: read_motor_data(motor_ptr->id, RID_V_BW);      break;
        case 34: read_motor_data(motor_ptr->id, RID_IQ_CL);     break;
        case 35: read_motor_data(motor_ptr->id, RID_VL_CL);     break;
        case 36: read_motor_data(motor_ptr->id, RID_CAN_BR);    break;
        case 37: read_motor_data(motor_ptr->id, RID_SUB_VER);   break;
        case 38: read_motor_data(motor_ptr->id, RID_U_OFF);     break;
        case 39: read_motor_data(motor_ptr->id, RID_V_OFF);     break;
        case 40: read_motor_data(motor_ptr->id, RID_K1);        break;
        case 41: read_motor_data(motor_ptr->id, RID_K2);        break;
        case 42: read_motor_data(motor_ptr->id, RID_M_OFF);     break;
        case 43: read_motor_data(motor_ptr->id, RID_DIR);       break;
        case 44: read_motor_data(motor_ptr->id, RID_P_M);       break;
        case 45: read_motor_data(motor_ptr->id, RID_X_OUT);     break;
        default: break;
    }
}

/**
  * @brief  接收并解析电机回传的寄存器参数
  */
void receive_motor_data(motor_t *motor_ptr, uint8_t *data)
{
    if (motor_ptr->tmp.read_flag == 0)
        return;

    float_type_u y;

    if (data[2] == 0x33)
    {
        uint16_t rid_value = data[3];
        y.b_val[0] = data[4];
        y.b_val[1] = data[5];
        y.b_val[2] = data[6];
        y.b_val[3] = data[7];

        switch (rid_value)
        {
            case RID_UV_VALUE: motor_ptr->tmp.UV_Value = y.f_val; motor_ptr->tmp.read_flag = 2;  break;
            case RID_KT_VALUE: motor_ptr->tmp.KT_Value = y.f_val; motor_ptr->tmp.read_flag = 3;  break;
            case RID_OT_VALUE: motor_ptr->tmp.OT_Value = y.f_val; motor_ptr->tmp.read_flag = 4;  break;
            case RID_OC_VALUE: motor_ptr->tmp.OC_Value = y.f_val; motor_ptr->tmp.read_flag = 5;  break;
            case RID_ACC:      motor_ptr->tmp.ACC      = y.f_val; motor_ptr->tmp.read_flag = 6;  break;
            case RID_DEC:      motor_ptr->tmp.DEC      = y.f_val; motor_ptr->tmp.read_flag = 7;  break;
            case RID_MAX_SPD:  motor_ptr->tmp.MAX_SPD  = y.f_val; motor_ptr->tmp.read_flag = 8;  break;
            case RID_MST_ID:   motor_ptr->tmp.MST_ID   = y.u_val; motor_ptr->tmp.read_flag = 9;  break;
            case RID_ESC_ID:   motor_ptr->tmp.ESC_ID   = y.u_val; motor_ptr->tmp.read_flag = 10; break;
            case RID_TIMEOUT:  motor_ptr->tmp.TIMEOUT  = y.u_val; motor_ptr->tmp.read_flag = 11; break;
            case RID_CMODE:    motor_ptr->tmp.cmode    = y.u_val; motor_ptr->tmp.read_flag = 12; break;
            case RID_DAMP:     motor_ptr->tmp.Damp     = y.f_val; motor_ptr->tmp.read_flag = 13; break;
            case RID_INERTIA:  motor_ptr->tmp.Inertia  = y.f_val; motor_ptr->tmp.read_flag = 14; break;
            case RID_HW_VER:   motor_ptr->tmp.hw_ver   = y.u_val; motor_ptr->tmp.read_flag = 15; break;
            case RID_SW_VER:   motor_ptr->tmp.sw_ver   = y.u_val; motor_ptr->tmp.read_flag = 16; break;
            case RID_SN:       motor_ptr->tmp.SN       = y.u_val; motor_ptr->tmp.read_flag = 17; break;
            case RID_NPP:      motor_ptr->tmp.NPP      = y.u_val; motor_ptr->tmp.read_flag = 18; break;
            case RID_RS:       motor_ptr->tmp.Rs       = y.f_val; motor_ptr->tmp.read_flag = 19; break;
            case RID_LS:       motor_ptr->tmp.Ls       = y.f_val; motor_ptr->tmp.read_flag = 20; break;
            case RID_FLUX:     motor_ptr->tmp.Flux     = y.f_val; motor_ptr->tmp.read_flag = 21; break;
            case RID_GR:       motor_ptr->tmp.Gr       = y.f_val; motor_ptr->tmp.read_flag = 22; break;
            case RID_PMAX:     motor_ptr->tmp.PMAX     = y.f_val; motor_ptr->tmp.read_flag = 23; break;
            case RID_VMAX:     motor_ptr->tmp.VMAX     = y.f_val; motor_ptr->tmp.read_flag = 24; break;
            case RID_TMAX:     motor_ptr->tmp.TMAX     = y.f_val; motor_ptr->tmp.read_flag = 25; break;
            case RID_I_BW:     motor_ptr->tmp.I_BW     = y.f_val; motor_ptr->tmp.read_flag = 26; break;
            case RID_KP_ASR:   motor_ptr->tmp.KP_ASR   = y.f_val; motor_ptr->tmp.read_flag = 27; break;
            case RID_KI_ASR:   motor_ptr->tmp.KI_ASR   = y.f_val; motor_ptr->tmp.read_flag = 28; break;
            case RID_KP_APR:   motor_ptr->tmp.KP_APR   = y.f_val; motor_ptr->tmp.read_flag = 29; break;
            case RID_KI_APR:   motor_ptr->tmp.KI_APR   = y.f_val; motor_ptr->tmp.read_flag = 30; break;
            case RID_OV_VALUE: motor_ptr->tmp.OV_Value = y.f_val; motor_ptr->tmp.read_flag = 31; break;
            case RID_GREF:     motor_ptr->tmp.GREF     = y.f_val; motor_ptr->tmp.read_flag = 32; break;
            case RID_DETA:     motor_ptr->tmp.Deta     = y.f_val; motor_ptr->tmp.read_flag = 33; break;
            case RID_V_BW:     motor_ptr->tmp.V_BW     = y.f_val; motor_ptr->tmp.read_flag = 34; break;
            case RID_IQ_CL:    motor_ptr->tmp.IQ_cl    = y.f_val; motor_ptr->tmp.read_flag = 35; break;
            case RID_VL_CL:    motor_ptr->tmp.VL_cl    = y.f_val; motor_ptr->tmp.read_flag = 36; break;
            case RID_CAN_BR:   motor_ptr->tmp.can_br   = y.u_val; motor_ptr->tmp.read_flag = 37; break;
            case RID_SUB_VER:  motor_ptr->tmp.sub_ver  = y.u_val; motor_ptr->tmp.read_flag = 38; break;
            case RID_U_OFF:    motor_ptr->tmp.u_off    = y.f_val; motor_ptr->tmp.read_flag = 39; break;
            case RID_V_OFF:    motor_ptr->tmp.v_off    = y.f_val; motor_ptr->tmp.read_flag = 40; break;
            case RID_K1:       motor_ptr->tmp.k1       = y.f_val; motor_ptr->tmp.read_flag = 41; break;
            case RID_K2:       motor_ptr->tmp.k2       = y.f_val; motor_ptr->tmp.read_flag = 42; break;
            case RID_M_OFF:    motor_ptr->tmp.m_off    = y.f_val; motor_ptr->tmp.read_flag = 43; break;
            case RID_DIR:      motor_ptr->tmp.dir      = y.u_val; motor_ptr->tmp.read_flag = 44; break;
            case RID_P_M:      motor_ptr->tmp.p_m      = y.f_val; motor_ptr->tmp.read_flag = 45; break;
            case RID_X_OUT:    motor_ptr->tmp.x_out    = y.f_val; motor_ptr->tmp.read_flag = 0;  break;
            default: break;
        }
    }
}
