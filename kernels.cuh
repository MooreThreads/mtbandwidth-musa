/*
 * SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef KERNELS_CUH_
#define KERNELS_CUH_

#if defined(NVBW_MUSA) || defined(NVBW_MUSA_SLICE) || defined(__MUSA__) || defined(__MUSACC__)

// The copy-kernel slice deliberately uses the MUSA runtime surface instead of
// the full nvbandwidth driver/NVML surface.  Keeping these aliases here makes
// the production launch API explicit and leaves the CUDA declarations below
// unchanged for the normal build.
#include <musa_runtime.h>

// The fixed oracle uses the CUDA driver spelling for setup and validation;
// map that surface to the equivalent MUSA driver API in this slice.
using CUresult = MUresult;
using CUdevice = MUdevice;
using CUcontext = MUcontext;
using CUstream = MUstream;
using CUdeviceptr = MUdeviceptr;
#define CUDA_SUCCESS MUSA_SUCCESS
#define CU_STREAM_DEFAULT MU_STREAM_DEFAULT
#define CU_MEMORYTYPE_DEVICE MU_MEMORYTYPE_DEVICE
#define CU_POINTER_ATTRIBUTE_MEMORY_TYPE MU_POINTER_ATTRIBUTE_MEMORY_TYPE
#define CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL MU_POINTER_ATTRIBUTE_DEVICE_ORDINAL
#define cuInit muInit
#define cuDeviceGet muDeviceGet
#define cuCtxCreate muCtxCreate
#define cuStreamCreate muStreamCreate
#define cuMemAlloc muMemAlloc
#define cuMemcpyHtoD muMemcpyHtoD
#define cuMemcpyDtoH muMemcpyDtoH
#define cuStreamSynchronize muStreamSynchronize
#define cuPointerGetAttribute muPointerGetAttribute
#define cuMemFree muMemFree
#define cuStreamDestroy muStreamDestroy
#define cuCtxDestroy muCtxDestroy

using nv_bw_stream_t = musaStream_t;
using nv_bw_error_t = musaError_t;

const unsigned long long DEFAULT_SPIN_KERNEL_TIMEOUT_MS = 10000ULL;

// Keep the slice on the portable typed-pointer path; the CUDA branch retains
// its cache-global intrinsics independently below.
#define NVBW_LOAD_UINT4(ptr) (*(ptr))
#define NVBW_STORE_UINT4(ptr, value) (*(ptr) = (value))

nv_bw_error_t launchSimpleCopyKernel(nv_bw_stream_t stream, uint4 *dst,
                                     const uint4 *src, size_t elementCount,
                                     unsigned int blockThreads,
                                     unsigned long long loopCount);
nv_bw_error_t launchStridingMemcpyKernel(nv_bw_stream_t stream, uint4 *dst,
                                          const uint4 *src, size_t elementCount,
                                          unsigned int blocks,
                                          unsigned int blockThreads,
                                          unsigned long long loopCount);

nv_bw_error_t spinKernel(volatile int *latch, nv_bw_stream_t stream,
                         unsigned long long timeoutMs = DEFAULT_SPIN_KERNEL_TIMEOUT_MS);
nv_bw_error_t spinKernelMultistage(volatile int *latch1, volatile int *latch2,
                                   nv_bw_stream_t stream,
                                   unsigned long long timeoutMs = DEFAULT_SPIN_KERNEL_TIMEOUT_MS);
nv_bw_error_t memsetKernel(nv_bw_stream_t stream, MUdeviceptr buffer,
                           MUdeviceptr pattern, unsigned long long num_elements,
                           unsigned int num_pattern_elements);
nv_bw_error_t memcmpKernel(nv_bw_stream_t stream, MUdeviceptr buffer,
                           MUdeviceptr pattern, unsigned long long num_elements,
                           unsigned int num_pattern_elements, MUdeviceptr errorFlag);

#else
#include <cuda.h>
#include "common.h"
#include "inline_common.h"

const unsigned long long DEFAULT_SPIN_KERNEL_TIMEOUT_MS = 10000ULL;   // 10 seconds

size_t copyKernel(MemcpyDescriptor &desc);
size_t copyKernelSplitWarp(MemcpyDescriptor &desc);
size_t copyKernelTMA(MemcpyDescriptor &desc);
size_t readOnlyKernel(MemcpyDescriptor &desc, CUdeviceptr* d_crc_out = nullptr);
size_t writeOnlyKernel(MemcpyDescriptor &desc);
CUresult verifyWriteOnlyKernel(CUstream stream, CUdeviceptr dstBuffer, size_t numElements,
                                unsigned int numThreadPerBlock, unsigned int expectedIteration,
                                CUdeviceptr d_errorCount);

size_t multicastCopy(CUdeviceptr dstBuffer, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount);
CUresult spinKernel(volatile int *latch, CUstream stream, unsigned long long timeoutMs = DEFAULT_SPIN_KERNEL_TIMEOUT_MS);
CUresult spinKernelMultistage(volatile int *latch1, volatile int *latch2, CUstream stream, unsigned long long timeoutMs = DEFAULT_SPIN_KERNEL_TIMEOUT_MS);
void preloadKernels(int deviceCount);

// Kernel function type for pointer chasing
using PtrChasingKernel = void (*)(CUstream stream, void* data, size_t size,
                                           unsigned int accesses, unsigned int targetBlock, unsigned int smCount);

void launchPtrChasingKernelSM(CUstream stream, void* data, size_t size,
                               unsigned int accesses, unsigned int targetBlock, unsigned int smCount);
void launchPtrChasingKernelTMA(CUstream stream, void* data, size_t size,
                                unsigned int accesses, unsigned int targetBlock, unsigned int smCount);

double latencyPtrChaseKernel(const int srcId, void* data, size_t size, unsigned long long latencyMemAccessCnt,
                              unsigned smCount, PtrChasingKernel kernel);
CUresult memsetKernel(CUstream stream, CUdeviceptr buffer, CUdeviceptr pattern, unsigned long long num_elements, unsigned int num_pattern_elements);
CUresult memcmpKernel(CUstream stream, CUdeviceptr buffer, CUdeviceptr pattern, unsigned long long num_elements, unsigned int num_pattern_elements, CUdeviceptr errorFlag);
CUresult multicastMemcmpKernel(CUstream stream, CUdeviceptr buffer, CUdeviceptr pattern, unsigned long long num_elements, unsigned int num_pattern_elements, CUdeviceptr errorFlag);

CUresult memclearKernelByWarpParity(CUstream stream, CUdeviceptr buffer, size_t size, bool clearOddWarpIndexed);

#endif  // NVBW_MUSA_SLICE
#endif  // KERNELS_CUH_
