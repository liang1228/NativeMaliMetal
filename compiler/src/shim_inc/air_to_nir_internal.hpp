// SPDX-License-Identifier: MIT
// Zero-Adreno / zero-freedreno adapter shadowing upstream air_to_nir_internal.hpp.
// Allows compiling upstream UniXNU/NativeMetal cpp/air-to-nir/src/air_to_nir.cpp 100% unmodified
// against Mesa 27 libnir.a and Mesa panfrost/compiler (PAN_ARCH=13).
#pragma once

#include "air_to_nir/air_to_nir.hpp"

#ifdef NM_AIR_HAS_MESA
#ifndef HAVE_FUNC_ATTRIBUTE_PACKED
#define HAVE_FUNC_ATTRIBUTE_PACKED 1
#endif
#ifndef MESA_DEBUG
#define MESA_DEBUG 0
#endif
#ifndef UTIL_ARCH_LITTLE_ENDIAN
#define UTIL_ARCH_LITTLE_ENDIAN 1
#endif
#ifndef UTIL_ARCH_BIG_ENDIAN
#define UTIL_ARCH_BIG_ENDIAN 0
#endif
#ifndef HAVE_PTHREAD
#define HAVE_PTHREAD 1
#endif
#ifndef HAVE_TIMESPEC_GET
#define HAVE_TIMESPEC_GET 1
#endif
#ifndef HAVE_STRUCT_TIMESPEC
#define HAVE_STRUCT_TIMESPEC 1
#endif

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

static_assert(sizeof(nir_instr_type) == 1, "ENUM_PACKED mismatch with Mesa libnir.a!");

/* Minimal opaque adapter replacing freedreno/ir3_compiler.h:
 * air_to_nir.cpp only ever passes `struct ir3_compiler *` to `ir3_get_compiler_options()`. */
struct ir3_compiler {
    const nir_shader_compiler_options *nir_opts;
};

static inline const nir_shader_compiler_options *
ir3_get_compiler_options(const struct ir3_compiler *compiler) {
    return compiler ? compiler->nir_opts : nullptr;
}
#endif

namespace nm::air {

#ifdef NM_AIR_HAS_MESA
struct NirBuildOutput {
    NmAirStatus status = NM_AIR_OK;
    std::string error_detail;
    nir_shader *nir = nullptr;
    LoweredReflectionMeta meta;
};

NirBuildOutput lower_air_to_nir(struct ir3_compiler *compiler,
                                const AirModule &mod,
                                const AirEntryPointMeta &entry,
                                const LoweringOptions &opts);
#endif

} // namespace nm::air
