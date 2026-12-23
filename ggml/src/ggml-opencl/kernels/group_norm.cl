#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef cl_intel_subgroups
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#else
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

#ifdef cl_intel_required_subgroup_size
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#define INTEL_GPU 1
#define REQD_SUBGROUP_SIZE_16 __attribute__((intel_reqd_sub_group_size(16)))
#define REQD_SUBGROUP_SIZE_32 __attribute__((intel_reqd_sub_group_size(32)))
#elif defined(cl_qcom_reqd_sub_group_size)
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_64  __attribute__((qcom_reqd_sub_group_size("half")))
#define REQD_SUBGROUP_SIZE_128 __attribute__((qcom_reqd_sub_group_size("full")))
#endif

inline float2 group_norm_stats(
    global const float * x, uint count, float eps
#if !(defined(cl_khr_subgroups) && (__OPENCL_VERSION__ >= 300 || !defined(GGML_OPENCL_USE_ADRENO_KERNELS)))
    , local float * l_sum
#endif
) {
    const uint tid = get_local_id(0);
    const uint step = get_local_size(0);
    const uint n4 = count / 4;
    const bool has_tail = tid < count % 4;
    const float x_tail = has_tail ? x[4 * n4 + tid] : 0.0f;

    float sum = x_tail;
    for (uint i = tid; i < n4; i += step) {
        sum += dot(vload4(i, x), (float4)(1.0f));
    }
#if defined(cl_khr_subgroups) && (__OPENCL_VERSION__ >= 300 || !defined(GGML_OPENCL_USE_ADRENO_KERNELS))
    const float mean = sub_group_reduce_add(sum) / count;
#else
    l_sum[tid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = step / 2; i > 0; i /= 2) {
        if (tid < i) {
            l_sum[tid] += l_sum[tid + i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mean = l_sum[0] / count;
    barrier(CLK_LOCAL_MEM_FENCE);
#endif

    const float d_tail = has_tail ? x_tail - mean : 0.0f;
    float sum_sq = d_tail * d_tail;
    for (uint i = tid; i < n4; i += step) {
        const float4 d = vload4(i, x) - mean;
        sum_sq += dot(d, d);
    }
#if defined(cl_khr_subgroups) && (__OPENCL_VERSION__ >= 300 || !defined(GGML_OPENCL_USE_ADRENO_KERNELS))
    const float var = sub_group_reduce_add(sum_sq) / count;
#else
    l_sum[tid] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = step / 2; i > 0; i /= 2) {
        if (tid < i) {
            l_sum[tid] += l_sum[tid + i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float var = l_sum[0] / count;
#endif

    // For in-place output, finish all vector reads before the scalar writes.
    barrier(CLK_GLOBAL_MEM_FENCE);
    return (float2)(mean, rsqrt(var + eps));
}

#if !defined(GGML_CL_ONLY) || GGML_CL_ONLY == 1
// Workgroup must be a subgroup
#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_32
#elif defined (ADRENO_GPU) && !defined(GGML_OPENCL_USE_ADRENO_KERNELS)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_group_norm(
        global float * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        int ne,
        int group_size,
        float eps
) {
    src0 = (global float  *)((global char *)src0 + offset0);
    dst  = (global float *)((global char *)dst  + offsetd);

    src0 += get_group_id(1) * ne;
    dst  += get_group_id(1) * ne;

#if !(defined(cl_khr_subgroups) && (__OPENCL_VERSION__ >= 300 || !defined(GGML_OPENCL_USE_ADRENO_KERNELS)))
    local float l_sum[1024];
#endif
    const int base = get_group_id(0) * group_size;
    const uint count = min(group_size, ne - base);
#if defined(cl_khr_subgroups) && (__OPENCL_VERSION__ >= 300 || !defined(GGML_OPENCL_USE_ADRENO_KERNELS))
    const float2 mean_scale = group_norm_stats(src0 + base, count, eps);
#else
    const float2 mean_scale = group_norm_stats(src0 + base, count, eps, l_sum);
#endif
    for (uint j = base + get_local_id(0); j < base + count; j += get_local_size(0)) {
        dst[j] = (src0[j] - mean_scale.x) * mean_scale.y;
    }
}
#endif

#if !defined(GGML_CL_ONLY) || GGML_CL_ONLY == 2
//------------------------------------------------------------------------------
// group_norm_mul_add
//------------------------------------------------------------------------------
#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_32
#elif defined (ADRENO_GPU) && !defined(GGML_OPENCL_USE_ADRENO_KERNELS)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_group_norm_mul_add(
        global float * src0, ulong offset0,
        global float * src1, ulong offset1,
        global float * src2, ulong offset2,
        global float * dst, ulong offsetd,
        int ne,
        int group_size,
        float eps
) {
    src0 = (global float *)((global char *)src0 + offset0) + (ulong)get_group_id(1)*ne;
    src1 = (global float *)((global char *)src1 + offset1) + (ulong)get_group_id(1)*ne;
    src2 = (global float *)((global char *)src2 + offset2) + (ulong)get_group_id(1)*ne;
    dst  = (global float *)((global char *)dst  + offsetd) + (ulong)get_group_id(1)*ne;

#if !(defined(cl_khr_subgroups) && (__OPENCL_VERSION__ >= 300 || !defined(GGML_OPENCL_USE_ADRENO_KERNELS)))
    local float l_sum[1024];
#endif
    const int base = get_group_id(0) * group_size;
    const uint count = min(group_size, ne - base);
#if defined(cl_khr_subgroups) && (__OPENCL_VERSION__ >= 300 || !defined(GGML_OPENCL_USE_ADRENO_KERNELS))
    const float2 mean_scale = group_norm_stats(src0 + base, count, eps);
#else
    const float2 mean_scale = group_norm_stats(src0 + base, count, eps, l_sum);
#endif
    for (uint j = base + get_local_id(0); j < base + count; j += get_local_size(0)) {
        dst[j] = (src0[j] - mean_scale.x) * mean_scale.y * src1[j] + src2[j];
    }
}
#endif
