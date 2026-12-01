/**
  ******************************************************************************
  * @file    bsp_fdcan.c
  * @brief   FDCAN 板级支持包（达妙电机通信适配）
  ******************************************************************************
  */
#include "bsp_fdcan.h"

/**
  * @brief  CAN 滤波器初始化
  * @note   配置为接收所有标准数据帧到 RX FIFO0（掩码全0匹配所有ID，兼容MST_ID为0或1）
  */
void can_filter_init(void)
{
    FDCAN_FilterTypeDef fdcan_filter;

    fdcan_filter.IdType = FDCAN_STANDARD_ID;
    fdcan_filter.FilterIndex = 0;
    fdcan_filter.FilterType = FDCAN_FILTER_MASK;
    fdcan_filter.FilterConfig = FDCAN_FILTER_TO_RXFIFO0;
    fdcan_filter.FilterID1 = 0x0000;
    fdcan_filter.FilterID2 = 0x0000;

    /* ---- 配置 FDCAN1 过滤器 (全通模式) ---- */
    if (HAL_FDCAN_ConfigFilter(&hfdcan1, &fdcan_filter) != HAL_OK)
    {
        Error_Handler();
    }
    if (HAL_FDCAN_ConfigGlobalFilter(&hfdcan1, FDCAN_REJECT, FDCAN_REJECT,
                                     FDCAN_REJECT_REMOTE, FDCAN_REJECT_REMOTE) != HAL_OK)
    {
        Error_Handler();
    }
    if (HAL_FDCAN_ConfigFifoWatermark(&hfdcan1, FDCAN_CFG_RX_FIFO0, 1) != HAL_OK)
    {
        Error_Handler();
    }

    /* ---- 配置 FDCAN2 过滤器 (全通模式) ---- */
    if (HAL_FDCAN_ConfigFilter(&hfdcan2, &fdcan_filter) != HAL_OK)
    {
        Error_Handler();
    }
    if (HAL_FDCAN_ConfigGlobalFilter(&hfdcan2, FDCAN_REJECT, FDCAN_REJECT,
                                     FDCAN_REJECT_REMOTE, FDCAN_REJECT_REMOTE) != HAL_OK)
    {
        Error_Handler();
    }
    if (HAL_FDCAN_ConfigFifoWatermark(&hfdcan2, FDCAN_CFG_RX_FIFO0, 1) != HAL_OK)
    {
        Error_Handler();
    }
}

/**
  * @brief  CAN 控制器启动与中断使能
  */
void bsp_can_init(void)
{
    can_filter_init();

    /* 启动 FDCAN1 */
    if (HAL_FDCAN_Start(&hfdcan1) != HAL_OK)
    {
        Error_Handler();
    }
    if (HAL_FDCAN_ActivateNotification(&hfdcan1,
                                       FDCAN_IT_RX_FIFO0_NEW_MESSAGE
                                           | FDCAN_IT_RX_FIFO0_WATERMARK
                                           | FDCAN_IT_TX_COMPLETE | FDCAN_IT_TX_FIFO_EMPTY | FDCAN_IT_BUS_OFF
                                           | FDCAN_IT_ARB_PROTOCOL_ERROR | FDCAN_IT_DATA_PROTOCOL_ERROR
                                           | FDCAN_IT_ERROR_PASSIVE | FDCAN_IT_ERROR_WARNING,
                                       0x00000F00) != HAL_OK)
    {
        Error_Handler();
    }

    /* 启动 FDCAN2 */
    if (HAL_FDCAN_Start(&hfdcan2) != HAL_OK)
    {
        Error_Handler();
    }
    if (HAL_FDCAN_ActivateNotification(&hfdcan2,
                                       FDCAN_IT_RX_FIFO0_NEW_MESSAGE
                                           | FDCAN_IT_RX_FIFO0_WATERMARK
                                           | FDCAN_IT_TX_COMPLETE | FDCAN_IT_TX_FIFO_EMPTY | FDCAN_IT_BUS_OFF
                                           | FDCAN_IT_ARB_PROTOCOL_ERROR | FDCAN_IT_DATA_PROTOCOL_ERROR
                                           | FDCAN_IT_ERROR_PASSIVE | FDCAN_IT_ERROR_WARNING,
                                       0x00000F00) != HAL_OK)
    {
        Error_Handler();
    }
}

/**
  * @brief  设置波特率
  * @param  hfdcan FDCAN 句柄
  * @param  mode   模式（经典 CAN 或 CAN FD）
  * @param  baud   波特率常量
  */
void bsp_fdcan_set_baud(hcan_t *hfdcan, uint8_t mode, uint8_t baud)
{
    uint32_t nom_brp = 1, nom_seg1 = 59, nom_seg2 = 20, nom_sjw = 20;
    uint32_t dat_brp = 1, dat_seg1 = 29, dat_seg2 = 10, dat_sjw = 10;

    /* nominal_baud = 80M / brp / (1 + seg1 + seg2) */
    if (mode == CAN_CLASS)
    {
        switch (baud)
        {
            case CAN_BR_125K: nom_brp = 4; nom_seg1 = 139; nom_seg2 = 20; nom_sjw = 20; break;
            case CAN_BR_200K: nom_brp = 2; nom_seg1 = 174; nom_seg2 = 25; nom_sjw = 25; break;
            case CAN_BR_250K: nom_brp = 2; nom_seg1 = 139; nom_seg2 = 20; nom_sjw = 20; break;
            case CAN_BR_500K: nom_brp = 1; nom_seg1 = 139; nom_seg2 = 20; nom_sjw = 20; break;
            case CAN_BR_1M:   nom_brp = 1; nom_seg1 = 59;  nom_seg2 = 20; nom_sjw = 20; break;
            default: break;
        }
        dat_brp = 1; dat_seg1 = 29; dat_seg2 = 10; dat_sjw = 10;
        hfdcan->Init.FrameFormat = FDCAN_FRAME_CLASSIC;
    }
    else if (mode == CAN_FD_BRS)
    {
        switch (baud)
        {
            case CAN_BR_2M:  dat_brp = 1; dat_seg1 = 29; dat_seg2 = 10; dat_sjw = 10; break;
            case CAN_BR_2M5: dat_brp = 1; dat_seg1 = 25; dat_seg2 = 6;  dat_sjw = 6;  break;
            case CAN_BR_3M2: dat_brp = 1; dat_seg1 = 19; dat_seg2 = 5;  dat_sjw = 5;  break;
            case CAN_BR_4M:  dat_brp = 1; dat_seg1 = 14; dat_seg2 = 5;  dat_sjw = 5;  break;
            case CAN_BR_5M:  dat_brp = 1; dat_seg1 = 13; dat_seg2 = 2;  dat_sjw = 2;  break;
            default: break;
        }
        nom_brp = 1; nom_seg1 = 59; nom_seg2 = 20; nom_sjw = 20;
        hfdcan->Init.FrameFormat = FDCAN_FRAME_FD_BRS;
    }

    if (HAL_FDCAN_DeInit(hfdcan) != HAL_OK)
    {
        Error_Handler();
    }

    hfdcan->Init.NominalPrescaler = nom_brp;
    hfdcan->Init.NominalTimeSeg1 = nom_seg1;
    hfdcan->Init.NominalTimeSeg2 = nom_seg2;
    hfdcan->Init.NominalSyncJumpWidth = nom_sjw;

    hfdcan->Init.DataPrescaler = dat_brp;
    hfdcan->Init.DataTimeSeg1 = dat_seg1;
    hfdcan->Init.DataTimeSeg2 = dat_seg2;
    hfdcan->Init.DataSyncJumpWidth = dat_sjw;

    if (HAL_FDCAN_Init(hfdcan) != HAL_OK)
    {
        Error_Handler();
    }
}

/**
  * @brief  发送 CAN 数据帧
  * @retval 0 成功，1 失败
  */
uint8_t fdcanx_send_data(hcan_t *hfdcan, uint16_t id, uint8_t *data, uint32_t len)
{
    FDCAN_TxHeaderTypeDef pTxHeader = {0};

    pTxHeader.Identifier = id;
    pTxHeader.IdType = FDCAN_STANDARD_ID;
    pTxHeader.TxFrameType = FDCAN_DATA_FRAME;

    switch (len)
    {
        case 1:  pTxHeader.DataLength = FDCAN_DLC_BYTES_1;  break;
        case 2:  pTxHeader.DataLength = FDCAN_DLC_BYTES_2;  break;
        case 3:  pTxHeader.DataLength = FDCAN_DLC_BYTES_3;  break;
        case 4:  pTxHeader.DataLength = FDCAN_DLC_BYTES_4;  break;
        case 5:  pTxHeader.DataLength = FDCAN_DLC_BYTES_5;  break;
        case 6:  pTxHeader.DataLength = FDCAN_DLC_BYTES_6;  break;
        case 7:  pTxHeader.DataLength = FDCAN_DLC_BYTES_7;  break;
        case 8:  pTxHeader.DataLength = FDCAN_DLC_BYTES_8;  break;
        case 12: pTxHeader.DataLength = FDCAN_DLC_BYTES_12; break;
        case 16: pTxHeader.DataLength = FDCAN_DLC_BYTES_16; break;
        case 20: pTxHeader.DataLength = FDCAN_DLC_BYTES_20; break;
        case 24: pTxHeader.DataLength = FDCAN_DLC_BYTES_24; break;
        case 32: pTxHeader.DataLength = FDCAN_DLC_BYTES_32; break;
        case 48: pTxHeader.DataLength = FDCAN_DLC_BYTES_48; break;
        case 64: pTxHeader.DataLength = FDCAN_DLC_BYTES_64; break;
        default: pTxHeader.DataLength = FDCAN_DLC_BYTES_8;  break;
    }

    pTxHeader.ErrorStateIndicator = FDCAN_ESI_ACTIVE;
    pTxHeader.BitRateSwitch = (hfdcan->Init.FrameFormat == FDCAN_FRAME_FD_BRS)
                                  ? FDCAN_BRS_ON
                                  : FDCAN_BRS_OFF;
    pTxHeader.FDFormat = (hfdcan->Init.FrameFormat == FDCAN_FRAME_CLASSIC)
                             ? FDCAN_CLASSIC_CAN
                             : FDCAN_FD_CAN;
    pTxHeader.TxEventFifoControl = FDCAN_NO_TX_EVENTS;
    pTxHeader.MessageMarker = 0;

    if (HAL_FDCAN_AddMessageToTxFifoQ(hfdcan, &pTxHeader, data) != HAL_OK)
    {
        return 1;
    }
    return 0;
}

/**
  * @brief  接收 CAN 数据帧
  * @retval 接收到的字节长度，0 表示未收到
  */
uint8_t fdcanx_receive(hcan_t *hfdcan, uint16_t *rec_id, uint8_t *buf)
{
    FDCAN_RxHeaderTypeDef pRxHeader;
    uint8_t len = 0;

    if (HAL_FDCAN_GetRxMessage(hfdcan, FDCAN_RX_FIFO0, &pRxHeader, buf) == HAL_OK)
    {
        *rec_id = pRxHeader.Identifier;
        if (pRxHeader.DataLength <= FDCAN_DLC_BYTES_8)
        {
            len = (uint8_t)pRxHeader.DataLength;
        }
        else if (pRxHeader.DataLength == FDCAN_DLC_BYTES_12) { len = 12; }
        else if (pRxHeader.DataLength == FDCAN_DLC_BYTES_16) { len = 16; }
        else if (pRxHeader.DataLength == FDCAN_DLC_BYTES_20) { len = 20; }
        else if (pRxHeader.DataLength == FDCAN_DLC_BYTES_24) { len = 24; }
        else if (pRxHeader.DataLength == FDCAN_DLC_BYTES_32) { len = 32; }
        else if (pRxHeader.DataLength == FDCAN_DLC_BYTES_48) { len = 48; }
        else if (pRxHeader.DataLength == FDCAN_DLC_BYTES_64) { len = 64; }

        return len;
    }
    return 0;
}

__weak void fdcan1_rx_callback(void)
{
}

__weak void fdcan2_rx_callback(void)
{
}

void HAL_FDCAN_RxFifo0Callback(FDCAN_HandleTypeDef *hfdcan, uint32_t RxFifo0ITs)
{
    if (hfdcan == &hfdcan1)
    {
        fdcan1_rx_callback();
    }
    else if (hfdcan == &hfdcan2)
    {
        fdcan2_rx_callback();
    }
}

void HAL_FDCAN_ErrorStatusCallback(FDCAN_HandleTypeDef *hfdcan, uint32_t ErrorStatusITs)
{
    if (ErrorStatusITs & FDCAN_IR_BO)
    {
        CLEAR_BIT(hfdcan->Instance->CCCR, FDCAN_CCCR_INIT);
    }
}
