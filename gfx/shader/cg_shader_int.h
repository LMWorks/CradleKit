// SPDX-License-Identifier: GPL-3.0-or-later
// What the shader translator's files share (cg_shader.cpp, cg_shader_reflect.cpp, cg_shader_tool.cpp,
// cg_shader_hooks.cpp): the result object, the reflection builders and SHA-256.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cradlegfx/shader.h"

namespace Shader::IR {
struct Program;
}

struct CgShaderResult {
    CgShaderStatus status = CG_SHADER_INVALID;
    std::string reason;
    std::vector<uint32_t> spirv;
    CgShaderReflection refl{};
    bool has_reflection = false;
    std::vector<CgShaderResource> resources;
    std::vector<CgShaderResource> pooled;   // (CgShaderReflection.pooled)
    std::vector<CgShaderAnswer> questions;
    std::vector<std::vector<uint32_t>> handle_programs;
    std::vector<const uint32_t*> handle_program_ptrs;
    std::vector<uint32_t> handle_program_sizes;
    uint64_t ns = 0;
};

namespace cg_shader {

// Applies the target's declaration-only differences to a portable translation.
bool materialize(std::vector<uint32_t> &spirv, const CgShaderHost &host);

// SHA-256 (FIPS 180-4), streaming
class Sha256 {
public:
    Sha256();
    void add(const void* data, size_t n);
    void finish(uint8_t out[32]);

private:
    void block(const uint8_t* p);
    uint32_t h[8];
    uint8_t buf[64];
    size_t used = 0;
    uint64_t total = 0;
};

// Fills r's reflection from the translated program and r->spirv (cg_shader_reflect.cpp)
void reflect_program(const Shader::IR::Program& program, CgShaderResult* r);
// What a header-only stage's program header says (its outputs)
void reflect_header(const uint8_t* sph, CgShaderReflection& rf);

} // namespace cg_shader
