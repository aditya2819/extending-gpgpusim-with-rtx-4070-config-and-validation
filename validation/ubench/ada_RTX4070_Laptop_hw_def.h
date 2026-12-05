// NVIDIA GeForce RTX 4070 Laptop GPU (AD106, Ada Lovelace, sm_89)
// Sources: NVIDIA Ada Lovelace architecture whitepaper; values read from this GPU with deviceQuery/nvidia-smi.
#ifndef ADA_RTX4070_LAPTOP_DEF_H
#define ADA_RTX4070_LAPTOP_DEF_H

#include "./common/common.h"
#include "./common/deviceQuery.h"

#define L1_SIZE (128 * 1024) // unified L1/shared per SM, same as GA10x


#define ISSUE_MODEL issue_model::single
#define CORE_MODEL core_model::subcore
#define DRAM_MODEL dram_model::GDDR6
#define WARP_SCHEDS_PER_SM 4

// Ada keeps the GA10x tensor core issue pattern for FP16 WMMA
#define SASS_hmma_per_PTX_wmma 2

#define L2_BANKS_PER_MEM_CHANNEL 2
#define L2_BANK_WIDTH_in_BYTE 32

#endif
