# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE hy4_key_pool_def.cpp)
endif()
if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE hy4_key_pool ACLNNTYPE aclnn)
endif()
add_ops_compile_options(OP_NAME Hy4KeyPool OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations -mllvm -cce-aicore-hoist-movemask=false)
