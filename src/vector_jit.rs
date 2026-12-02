//! AVX-512 lowering of the vector ops (child module of [crate::jit])
//!
//! Design:
//! - Vector register `vN` is pinned to `zmmN`. There are no scratch vector or mask registers.
//! - The JIT pre-scans the program for the set of vector registers it uses (the "used set"). If
//!   the set is empty nothing in the generated code changes.
//! - [EbpfVm::vector_registers] is the canonical state outside of JIT code. The entry prologue
//!   loads the used set from it, the epilogue stores it back. Every call into host code
//!   ([JitCompiler::emit_rust_call]) stores the used set before and loads it again afterwards,
//!   because host code may clobber all vector registers. `vzeroupper` precedes every host call
//!   and the return to the host to avoid AVX/SSE transition penalties.
//! - All memory accesses (vector and scalar) of a program using vector ops go through the
//!   translation subroutines below. They translate the address inline using only general
//!   purpose registers if the memory mapping is aligned and the access is plain (in bounds,
//!   not gapped, permitted). Everything else goes to [MemoryMapping::map_with_access_violation_handler]
//!   which is exactly what the scalar path calls. So results, errors and CUs match.

use super::*;
use crate::{
    error::StableResult,
    memory_region::{jit_region_layout, AccessType, JitRegionTable},
    vector::{op, VectorInsn, VECTOR_REGISTERS, VECTOR_SIZE},
    x86_evex::{EvexInstruction, Map::*, Prefix::*, VZEROUPPER},
};

/// Machine code length of the vector subroutines (prologue and translation), upper bound
pub(super) const MAX_VECTOR_SUBROUTINES_MACHINE_CODE_LENGTH: usize = 32 * 1024;

/// Lengths of the memory accesses which have a translation subroutine
const TRANSLATION_LENGTHS: [u64; 5] = [1, 2, 4, 8, VECTOR_SIZE as u64];

/// Returns the name of a host CPU feature the lowering needs but is missing
pub(super) fn missing_host_feature() -> Option<&'static str> {
    [
        (is_x86_feature_detected!("avx512f"), "avx512f"),
        (is_x86_feature_detected!("avx512bw"), "avx512bw"),
        (is_x86_feature_detected!("avx512dq"), "avx512dq"),
        (is_x86_feature_detected!("avx512vnni"), "avx512vnni"),
    ]
    .iter()
    .find_map(|&(detected, name)| (!detected).then_some(name))
}

/// Returns the anchor of the translation subroutine for the given access
fn translation_anchor(access_type: AccessType, len: u64) -> usize {
    let index = TRANSLATION_LENGTHS.iter().position(|l| *l == len).unwrap();
    ANCHOR_VECTOR_TRANSLATE
        + (access_type == AccessType::Store) as usize * TRANSLATION_LENGTHS.len()
        + index
}

/// Slow path of the translation subroutines
///
/// Writes `Ok(host_address)` or the error of the access to `result`.
extern "C" fn translate_slow_path(
    result: &mut ProgramResult,
    memory_mapping: &mut MemoryMapping,
    vm_addr: u64,
    len: u64,
    access_type: u64,
) {
    #[cfg(test)]
    SLOW_PATH_CALLS.with(|calls| calls.set(calls.get() + 1));
    let access_type = if access_type == 0 {
        AccessType::Load
    } else {
        AccessType::Store
    };
    *result = match memory_mapping.map_with_access_violation_handler(access_type, vm_addr, len) {
        StableResult::Ok(host_buffer) => ProgramResult::Ok(host_buffer.ptr().cast::<u8>() as u64),
        StableResult::Err(err) => ProgramResult::Err(err),
    };
}

/// The lowering of a vector op
///
/// If `memory` is set, the address in `r1` is first translated into `REGISTER_SCRATCH` (R11)
/// and the instruction accesses memory through it.
pub(crate) struct Lowering {
    pub(crate) memory: Option<(AccessType, u64)>,
    pub(crate) instruction: EvexInstruction,
}

/// Lowers a vector op to AVX-512, see the avx-512 column of the spec
pub(crate) fn lower(v: &VectorInsn) -> Lowering {
    type E = EvexInstruction;
    let (o, a, b, imm8) = (v.out, v.in0, v.in1, v.imm8);
    let r1 = REGISTER_MAP[1] as u8;
    // out ← f(in0, in1)
    let binary = |map, w, opcode| E::rrr(P66, map, w, opcode, o, a, b);
    // out ← f(in0)
    let unary = |w, opcode| E::rr(P66, M0F38, w, opcode, o, a);
    // out ← f(in0, imm8), ModRM.reg is an opcode extension and EVEX.vvvv the destination
    let shift = |w, opcode, extension| E::rrr(P66, M0F, w, opcode, extension, o, a).imm(imm8);
    let mut memory = None;
    let mut load = |access_type: AccessType, len: u64, instruction: E| {
        memory = Some((access_type, len));
        instruction.mem(REGISTER_SCRATCH, 0)
    };
    let instruction = match v.info.op {
        op::LD => load(AccessType::Load, 64, E::rr(PF3, M0F, true, 0x6f, o, 0)), // vmovdqu64
        op::ST => load(AccessType::Store, 64, E::rr(PF3, M0F, true, 0x7f, a, 0)), // vmovdqu64
        op::LDBC_D => load(AccessType::Load, 4, E::rr(P66, M0F38, false, 0x58, o, 0)), // vpbroadcastd
        op::LDBC_Q => load(AccessType::Load, 8, E::rr(P66, M0F38, true, 0x59, o, 0)), // vpbroadcastq
        op::SPLAT_D => E::rr(P66, M0F38, false, 0x7c, o, r1), // vpbroadcastd
        op::ZERO => E::rrr(P66, M0F, false, 0xef, o, o, o),   // vpxord
        op::MOV => E::rr(P66, M0F, true, 0x6f, o, a),         // vmovdqa64
        op::ADD_W => binary(M0F, false, 0xfd),                // vpaddw
        op::ADD_Q => binary(M0F, true, 0xd4),                 // vpaddq
        op::SUB_W => binary(M0F, false, 0xf9),                // vpsubw
        op::SUB_Q => binary(M0F, true, 0xfb),                 // vpsubq
        op::MULLO_W => binary(M0F, false, 0xd5),              // vpmullw
        op::MULLO_Q => binary(M0F38, true, 0x40),             // vpmullq
        op::MULHI_W => binary(M0F, false, 0xe5),              // vpmulhw
        op::MAX_D => binary(M0F38, false, 0x3d),              // vpmaxsd
        op::MIN_D => binary(M0F38, false, 0x39),              // vpminsd
        op::MINU_Q => binary(M0F38, true, 0x3b),              // vpminuq
        op::ABS_Q => unary(true, 0x1f),                       // vpabsq
        op::MINU_W => binary(M0F38, false, 0x3a),             // vpminuw
        op::AND => binary(M0F, true, 0xdb),                   // vpandq
        op::XOR => binary(M0F, true, 0xef),                   // vpxorq
        op::TERNLOG => E::rrr(P66, M0F3A, true, 0x25, o, a, b).imm(imm8), // vpternlogq
        op::SHLI_Q => shift(true, 0x73, 6),                   // vpsllq
        op::SHRI_Q => shift(true, 0x73, 2),                   // vpsrlq
        op::SARI_D => shift(false, 0x72, 4),                  // vpsrad
        op::SARI_Q => shift(true, 0x72, 4),                   // vpsraq
        op::ROLI_Q => shift(true, 0x72, 1),                   // vprolq
        op::ROLV_Q => binary(M0F38, true, 0x15),              // vprolvq
        op::DPBUSD => binary(M0F38, false, 0x50),             // vpdpbusd
        op::DPWSSD => binary(M0F38, false, 0x52),             // vpdpwssd
        op::MADDWD => binary(M0F, false, 0xf5),               // vpmaddwd
        op::PERMQ => binary(M0F38, true, 0x36),               // vpermq
        op::SHUFB => binary(M0F38, false, 0x00),              // vpshufb
        op::PERM2_W => binary(M0F38, true, 0x7d),             // vpermt2w (out is table 1)
        op::PERM2_Q => binary(M0F38, true, 0x7e),             // vpermt2q (out is table 1)
        // in0 is the ModRM.reg operand
        op::NARROWUS_D_B => E::rr(PF3, M0F38, false, 0x11, a, o), // vpmovusdb
        _ => unreachable!("every op has a lowering"),
    };
    Lowering {
        memory,
        instruction,
    }
}

impl<C: ContextObject> JitCompiler<'_, C> {
    fn emit_evex_instruction(&mut self, instruction: &EvexInstruction) {
        let (bytes, len) = instruction.encode();
        for byte in &bytes[..len] {
            self.emit::<u8>(*byte);
        }
        self.emit_random_noop();
    }

    /// Emits the lowering of the vector op `insn`
    pub(super) fn emit_vector_op(&mut self, insn: &ebpf::Insn) {
        let Ok(vector_insn) = VectorInsn::decode(insn) else {
            // Only reachable if the program was not verified. Same error as the interpreter.
            self.emit_ins(X86Instruction::load_immediate(
                REGISTER_SCRATCH,
                self.pc as i64,
            ));
            self.emit_ins(X86Instruction::jump_immediate(
                self.relative_to_anchor(ANCHOR_CALL_UNSUPPORTED_INSTRUCTION, 5),
            ));
            return;
        };
        let lowering = lower(&vector_insn);
        if let Some((access_type, len)) = lowering.memory {
            if vector_insn.off == 0 {
                self.emit_ins(X86Instruction::mov(
                    OperandSize::S64,
                    REGISTER_MAP[1],
                    REGISTER_SCRATCH,
                ));
            } else {
                self.emit_vm_address(REGISTER_MAP[1], vector_insn.off as i64, true);
            }
            self.emit_vector_translation_call(access_type, len);
        }
        self.emit_evex_instruction(&lowering.instruction);
    }

    /// Stores (`to_vm == true`) or loads the used vector registers to / from [EbpfVm::vector_registers]
    pub(super) fn emit_vector_registers_spill(&mut self, to_vm: bool) {
        let base = self.slot_in_vm(RuntimeEnvironmentSlot::VectorRegisters);
        for reg in 0..VECTOR_REGISTERS as u8 {
            if self.vector_registers_used & (1 << reg) != 0 {
                let instruction = EvexInstruction::rr(
                    PF3,
                    M0F,
                    true,
                    if to_vm { 0x7f } else { 0x6f },
                    reg,
                    0,
                ) // vmovdqu64
                .mem(REGISTER_PTR_TO_VM, base + reg as i32 * VECTOR_SIZE as i32);
                self.emit_evex_instruction(&instruction);
            }
        }
        if to_vm {
            for byte in VZEROUPPER {
                self.emit::<u8>(byte);
            }
        }
    }

    /// Computes `reg + constant` (wrapping, like the scalar path) into REGISTER_SCRATCH
    fn emit_vm_address(&mut self, reg: X86Register, constant: i64, user_provided: bool) {
        if user_provided && self.should_sanitize_constant(constant) {
            self.emit_sanitized_load_immediate(REGISTER_SCRATCH, constant);
        } else {
            self.emit_ins(X86Instruction::load_immediate(REGISTER_SCRATCH, constant));
        }
        self.emit_ins(X86Instruction::alu(
            OperandSize::S64,
            0x01,
            reg,
            REGISTER_SCRATCH,
            None,
        ));
    }

    /// Emits a call to the translation subroutine, the vm address must be in REGISTER_SCRATCH
    ///
    /// Afterwards REGISTER_SCRATCH contains the host address. All other registers are preserved.
    fn emit_vector_translation_call(&mut self, access_type: AccessType, len: u64) {
        // Store self.pc in the stack slot the slow path expects (see emit_address_translation)
        self.emit_ins(X86Instruction::store_immediate(
            OperandSize::S64,
            RSP,
            X86IndirectAccess::OffsetIndexShift(-16, RSP, 0),
            self.pc as i64,
        ));
        self.emit_ins(X86Instruction::call_immediate(
            self.relative_to_anchor(translation_anchor(access_type, len), 5),
        ));
    }

    /// Replaces [JitCompiler::emit_address_translation] in programs using vector ops
    pub(super) fn emit_vector_address_translation(
        &mut self,
        dst: Option<X86Register>,
        vm_addr: Value,
        len: u64,
        value: Option<Value>,
    ) {
        match vm_addr {
            Value::RegisterPlusConstant64(reg, constant, user_provided) => {
                self.emit_vm_address(reg, constant, user_provided);
            }
            _ => {
                #[cfg(debug_assertions)]
                unreachable!();
            }
        }
        self.emit_vector_translation_call(
            if dst.is_some() {
                AccessType::Load
            } else {
                AccessType::Store
            },
            len,
        );
        let size = match len {
            1 => OperandSize::S8,
            2 => OperandSize::S16,
            4 => OperandSize::S32,
            _ => OperandSize::S64,
        };
        let host_address = X86IndirectAccess::Offset(0);
        match (dst, value) {
            (Some(dst), _) => self.emit_ins(X86Instruction::load(
                size,
                REGISTER_SCRATCH,
                dst,
                host_address,
            )),
            (None, Some(Value::Register(src))) => self.emit_ins(X86Instruction::store(
                size,
                src,
                REGISTER_SCRATCH,
                host_address,
            )),
            (None, Some(Value::Constant64(constant, user_provided))) => {
                if user_provided && self.should_sanitize_constant(constant) {
                    // Borrow a guest register, the red zone below RSP is free here
                    let temporary = REGISTER_MAP[0];
                    let stack_slot = X86IndirectAccess::OffsetIndexShift(-8, RSP, 0);
                    self.emit_ins(X86Instruction::store(
                        OperandSize::S64,
                        temporary,
                        RSP,
                        stack_slot,
                    ));
                    self.emit_sanitized_load_immediate(temporary, constant);
                    self.emit_ins(X86Instruction::store(
                        size,
                        temporary,
                        REGISTER_SCRATCH,
                        host_address,
                    ));
                    self.emit_ins(X86Instruction::load(
                        OperandSize::S64,
                        RSP,
                        temporary,
                        stack_slot,
                    ));
                } else {
                    self.emit_ins(X86Instruction::store_immediate(
                        size,
                        REGISTER_SCRATCH,
                        host_address,
                        constant,
                    ));
                }
            }
            _ => {
                #[cfg(debug_assertions)]
                unreachable!();
            }
        }
    }

    fn relative_to_offset(&self, target_offset: usize, instruction_length: usize) -> i32 {
        target_offset as i32 - (self.offset_in_text_section + instruction_length) as i32
    }

    /// Emits the entry prologue and the translation subroutines
    pub(super) fn emit_vector_subroutines(&mut self) {
        // Entry prologue: load the used vector registers, then jump to the entrypoint
        self.set_anchor(ANCHOR_VECTOR_PROLOGUE);
        self.emit_vector_registers_spill(false);
        let jump_offset =
            self.relative_to_target_pc(self.executable.get_entrypoint_instruction_offset(), 5);
        self.emit_ins(X86Instruction::jump_immediate(jump_offset));

        // Translation subroutines
        // Input: vm address in REGISTER_SCRATCH, guest pc in X86IndirectAccess::OffsetIndexShift(-8, RSP, 0)
        // Output: host address in REGISTER_SCRATCH, or throws the error of the access
        let layout = jit_region_layout();
        let virtual_address_bits = ebpf::VIRTUAL_ADDRESS_BITS as i64;
        for access_type in [AccessType::Load, AccessType::Store] {
            for len in TRANSLATION_LENGTHS {
                // Slow path, emitted first so that the fast path can branch backwards to it
                let temporaries = [(RAX, -16), (RDX, -24)];
                let slow_path_restoring_temporaries = self.offset_in_text_section;
                if layout.is_some() {
                    for (reg, offset) in temporaries {
                        self.emit_ins(X86Instruction::load(
                            OperandSize::S64,
                            RSP,
                            reg,
                            X86IndirectAccess::OffsetIndexShift(offset, RSP, 0),
                        ));
                    }
                }
                if layout.is_none() {
                    self.set_anchor(translation_anchor(access_type, len));
                }
                if self.config.enable_instruction_meter {
                    self.emit_ins(X86Instruction::alu(
                        OperandSize::S64,
                        0x3B,
                        REGISTER_INSTRUCTION_METER,
                        RSP,
                        Some(X86IndirectAccess::OffsetIndexShift(-8, RSP, 0)),
                    )); // cmp REGISTER_INSTRUCTION_METER, pc (on rsp);
                    self.emit_ins(X86Instruction::conditional_jump_immediate(
                        0x86,
                        self.relative_to_anchor(ANCHOR_THROW_EXCEEDED_MAX_INSTRUCTIONS, 6),
                    ));
                }
                // skip over the pc slot pushed by the caller, we'll pop it before returning
                self.emit_ins(X86Instruction::alu_immediate(
                    OperandSize::S64,
                    0x81,
                    5,
                    RSP,
                    8,
                    None,
                )); // RSP -= 8
                self.emit_rust_call(
                    Value::Constant64(translate_slow_path as *const u8 as i64, false),
                    &[
                        Argument {
                            index: 2,
                            value: Value::Register(REGISTER_SCRATCH),
                        }, // Specify first as the src register could be overwritten by other arguments
                        Argument {
                            index: 3,
                            value: Value::Constant64(len as i64, false),
                        },
                        Argument {
                            index: 4,
                            value: Value::Constant64(
                                (access_type == AccessType::Store) as i64,
                                false,
                            ),
                        },
                        Argument {
                            index: 1,
                            value: Value::RegisterIndirect(
                                REGISTER_PTR_TO_VM,
                                self.slot_in_vm(RuntimeEnvironmentSlot::MemoryMapping),
                                false,
                            ),
                        },
                        Argument {
                            index: 0,
                            value: Value::RegisterPlusConstant32(
                                REGISTER_PTR_TO_VM,
                                self.slot_in_vm(RuntimeEnvironmentSlot::ProgramResult),
                                false,
                            ),
                        },
                    ],
                    None,
                );
                // Throw error if the result indicates one
                self.emit_result_is_err();
                self.emit_ins(X86Instruction::pop(REGISTER_SCRATCH)); // REGISTER_SCRATCH = pc
                self.emit_ins(X86Instruction::conditional_jump_immediate(
                    0x85,
                    self.relative_to_anchor(ANCHOR_THROW_EXCEPTION, 6),
                ));
                // unwrap() the host address into REGISTER_SCRATCH
                self.emit_ins(X86Instruction::load(
                    OperandSize::S64,
                    REGISTER_PTR_TO_VM,
                    REGISTER_SCRATCH,
                    X86IndirectAccess::Offset(
                        self.slot_in_vm(RuntimeEnvironmentSlot::ProgramResult)
                            + std::mem::size_of::<u64>() as i32,
                    ),
                ));
                self.emit_ins(X86Instruction::return_near());

                let Some(layout) = layout else {
                    continue;
                };
                // Fast path, mirrors MemoryMapping::map() for AlignedMemoryMapping and non-gapped regions
                self.set_anchor(translation_anchor(access_type, len));
                // Like the slow path, never access memory beyond the instruction meter limit
                if self.config.enable_instruction_meter {
                    self.emit_ins(X86Instruction::alu(
                        OperandSize::S64,
                        0x3B,
                        REGISTER_INSTRUCTION_METER,
                        RSP,
                        Some(X86IndirectAccess::OffsetIndexShift(-8, RSP, 0)),
                    )); // cmp REGISTER_INSTRUCTION_METER, pc (on rsp);
                    self.emit_ins(X86Instruction::conditional_jump_immediate(
                        0x86,
                        self.relative_to_anchor(ANCHOR_THROW_EXCEEDED_MAX_INSTRUCTIONS, 6),
                    ));
                }
                for (reg, offset) in temporaries {
                    self.emit_ins(X86Instruction::store(
                        OperandSize::S64,
                        reg,
                        RSP,
                        X86IndirectAccess::OffsetIndexShift(offset, RSP, 0),
                    ));
                }
                let table = std::mem::offset_of!(MemoryMapping, jit_region_table) as i32;
                let slow_path = |jit: &mut Self, condition: u8| {
                    let offset = jit.relative_to_offset(slow_path_restoring_temporaries, 6);
                    jit.emit_ins(X86Instruction::conditional_jump_immediate(
                        condition, offset,
                    ));
                };
                // RAX = &MemoryMapping
                self.emit_ins(X86Instruction::load(
                    OperandSize::S64,
                    REGISTER_PTR_TO_VM,
                    RAX,
                    X86IndirectAccess::Offset(
                        self.slot_in_vm(RuntimeEnvironmentSlot::MemoryMapping),
                    ),
                ));
                // The region size must be the one this code was compiled for
                self.emit_ins(X86Instruction::cmp_immediate(
                    OperandSize::S64,
                    RAX,
                    virtual_address_bits,
                    Some(X86IndirectAccess::Offset(
                        table + std::mem::offset_of!(JitRegionTable, virtual_address_bits) as i32,
                    )),
                ));
                slow_path(self, 0x85); // jne
                                       // RDX = region index = vm_addr >> virtual_address_bits, must be < table.len
                self.emit_ins(X86Instruction::mov(OperandSize::S64, REGISTER_SCRATCH, RDX));
                self.emit_ins(X86Instruction::alu_immediate(
                    OperandSize::S64,
                    0xc1,
                    5,
                    RDX,
                    virtual_address_bits,
                    None,
                ));
                self.emit_ins(X86Instruction::cmp(
                    OperandSize::S64,
                    RDX,
                    RAX,
                    Some(X86IndirectAccess::Offset(
                        table + std::mem::offset_of!(JitRegionTable, len) as i32,
                    )),
                ));
                slow_path(self, 0x86); // jbe: table.len <= index
                                       // RDX = &regions[index]
                self.emit_imul_rdx_immediate(layout.size as i32);
                self.emit_ins(X86Instruction::alu(
                    OperandSize::S64,
                    0x03,
                    RDX,
                    RAX,
                    Some(X86IndirectAccess::Offset(
                        table + std::mem::offset_of!(JitRegionTable, regions) as i32,
                    )),
                ));
                // Gapped regions take the slow path
                self.emit_ins(X86Instruction::cmp_immediate(
                    OperandSize::S8,
                    RDX,
                    63,
                    Some(X86IndirectAccess::Offset(layout.vm_gap_shift as i32)),
                ));
                slow_path(self, 0x85); // jne
                if access_type == AccessType::Store {
                    // Stores need HostBuffer::Mutable
                    self.emit_ins(X86Instruction::cmp_immediate(
                        OperandSize::S64,
                        RDX,
                        1,
                        Some(X86IndirectAccess::Offset(layout.host_tag as i32)),
                    ));
                    slow_path(self, 0x85); // jne
                }
                // RAX = begin_offset = vm_addr - region.vm_addr, must not underflow
                self.emit_ins(X86Instruction::mov(OperandSize::S64, REGISTER_SCRATCH, RAX));
                self.emit_ins(X86Instruction::alu(
                    OperandSize::S64,
                    0x2b,
                    RAX,
                    RDX,
                    Some(X86IndirectAccess::Offset(layout.vm_addr as i32)),
                ));
                slow_path(self, 0x82); // jb
                                       // RAX = end_offset = begin_offset + len, must not overflow and be <= host length
                self.emit_ins(X86Instruction::alu_immediate(
                    OperandSize::S64,
                    0x81,
                    0,
                    RAX,
                    len as i64,
                    None,
                ));
                slow_path(self, 0x82); // jc
                self.emit_ins(X86Instruction::alu(
                    OperandSize::S64,
                    0x3b,
                    RAX,
                    RDX,
                    Some(X86IndirectAccess::Offset(layout.host_len as i32)),
                ));
                slow_path(self, 0x87); // ja
                                       // REGISTER_SCRATCH = host_ptr + end_offset - len
                self.emit_ins(X86Instruction::alu(
                    OperandSize::S64,
                    0x03,
                    RAX,
                    RDX,
                    Some(X86IndirectAccess::Offset(layout.host_ptr as i32)),
                ));
                self.emit_ins(X86Instruction::lea(
                    OperandSize::S64,
                    RAX,
                    REGISTER_SCRATCH,
                    Some(X86IndirectAccess::Offset(-(len as i32))),
                ));
                for (reg, offset) in temporaries {
                    self.emit_ins(X86Instruction::load(
                        OperandSize::S64,
                        RSP,
                        reg,
                        X86IndirectAccess::OffsetIndexShift(offset, RSP, 0),
                    ));
                }
                self.emit_ins(X86Instruction::return_near());
            }
        }
    }

    /// `imul rdx, rdx, immediate`
    fn emit_imul_rdx_immediate(&mut self, immediate: i32) {
        self.emit::<u8>(0x48); // REX.W
        self.emit::<u8>(0x69);
        self.emit::<u8>(0xd2); // ModRM: rdx, rdx
        self.emit::<i32>(immediate);
        self.emit_random_noop();
    }
}

#[cfg(test)]
thread_local! {
    /// Number of calls of the slow path on this thread
    static SLOW_PATH_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        aligned_memory::AlignedMemory,
        memory_region::MemoryRegion,
        program::{BuiltinProgram, FunctionRegistry, SBPFVersion},
        vector::{encode, encode_with_offset, Kind, OPS},
        vm::{CallFrame, ExecutionMode},
    };
    use std::{io::Write, process::Command, sync::Arc};

    fn decode(word: u64) -> VectorInsn {
        VectorInsn::decode(&ebpf::get_insn(&word.to_le_bytes(), 0)).unwrap()
    }

    fn encode_evex(instruction: &EvexInstruction) -> Vec<u8> {
        let (bytes, len) = instruction.encode();
        bytes[..len].to_vec()
    }

    /// Expected Intel syntax disassembly of `lower(v)` as printed by LLVM
    fn expected_disassembly(v: &VectorInsn) -> String {
        let (o, a, b, i) = (v.out, v.in0, v.in1, v.imm8);
        let binary = |mnemonic: &str| format!("{mnemonic} zmm{o}, zmm{a}, zmm{b}");
        let shift = |mnemonic: &str| format!("{mnemonic} zmm{o}, zmm{a}, {i}");
        match v.info.op {
            op::LD => format!("vmovdqu64 zmm{o}, zmmword ptr [r11]"),
            op::ST => format!("vmovdqu64 zmmword ptr [r11], zmm{a}"),
            op::LDBC_D => format!("vpbroadcastd zmm{o}, dword ptr [r11]"),
            op::LDBC_Q => format!("vpbroadcastq zmm{o}, qword ptr [r11]"),
            op::SPLAT_D => format!("vpbroadcastd zmm{o}, esi"),
            op::ZERO => format!("vpxord zmm{o}, zmm{o}, zmm{o}"),
            op::MOV => format!("vmovdqa64 zmm{o}, zmm{a}"),
            op::ADD_W => binary("vpaddw"),
            op::ADD_Q => binary("vpaddq"),
            op::SUB_W => binary("vpsubw"),
            op::SUB_Q => binary("vpsubq"),
            op::MULLO_W => binary("vpmullw"),
            op::MULLO_Q => binary("vpmullq"),
            op::MULHI_W => binary("vpmulhw"),
            op::MAX_D => binary("vpmaxsd"),
            op::MIN_D => binary("vpminsd"),
            op::MINU_Q => binary("vpminuq"),
            op::ABS_Q => format!("vpabsq zmm{o}, zmm{a}"),
            op::MINU_W => binary("vpminuw"),
            op::AND => binary("vpandq"),
            op::XOR => binary("vpxorq"),
            op::TERNLOG => format!("vpternlogq zmm{o}, zmm{a}, zmm{b}, {i}"),
            op::SHLI_Q => shift("vpsllq"),
            op::SHRI_Q => shift("vpsrlq"),
            op::SARI_D => shift("vpsrad"),
            op::SARI_Q => shift("vpsraq"),
            op::ROLI_Q => shift("vprolq"),
            op::ROLV_Q => binary("vprolvq"),
            op::DPBUSD => binary("vpdpbusd"),
            op::DPWSSD => binary("vpdpwssd"),
            op::MADDWD => binary("vpmaddwd"),
            op::PERMQ => binary("vpermq"),
            op::SHUFB => binary("vpshufb"),
            op::PERM2_W => binary("vpermt2w"),
            op::PERM2_Q => binary("vpermt2q"),
            op::NARROWUS_D_B => format!("vpmovusdb xmm{o}, zmm{a}"),
            _ => unreachable!(),
        }
    }

    /// Disassembles `code` with LLVM into one normalized line per instruction
    fn llvm_disassemble(code: &[Vec<u8>]) -> Option<Vec<String>> {
        let llvm_mc = ["llvm-mc-19", "llvm-mc"]
            .iter()
            .find(|tool| Command::new(tool).arg("--version").output().is_ok())?;
        let mut child = Command::new(llvm_mc)
            .args([
                "--disassemble",
                "-triple=x86_64",
                "--output-asm-variant=1",
                "-mattr=+avx512f,+avx512bw,+avx512dq,+avx512vnni",
            ])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .ok()?;
        let input: String = code
            .iter()
            .map(|bytes| {
                bytes
                    .iter()
                    .map(|b| format!("{b:#04x} "))
                    .collect::<String>()
                    + "\n"
            })
            .collect();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(
            output.stderr.is_empty(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Some(
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .map(|line| {
                    line.split('#')
                        .next()
                        .unwrap()
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .filter(|line| !line.is_empty() && !line.starts_with('.'))
                .collect(),
        )
    }

    /// Every EVEX (and VEX) encoding the JIT emits, checked against LLVM's disassembler
    #[test]
    fn test_encodings_against_llvm() {
        let mut code = vec![];
        let mut expected = vec![];
        for info in OPS {
            let kind = info.kind;
            let imm8s: Vec<u8> = (0..=255).filter(|i| info.imm8_is_valid(*i)).collect();
            for (k, (o, a, b)) in [
                (3, 4, 5),
                (15, 12, 8),
                (0, 15, 11),
                (14, 9, 1),
                (8, 13, 10),
                (7, 7, 7),
            ]
            .iter()
            .copied()
            .enumerate()
            {
                let (o, a, b) = (
                    o * kind.uses_out() as u8,
                    a * kind.uses_in0() as u8,
                    b * kind.uses_in1() as u8,
                );
                let imm8 = imm8s[(k * 37) % imm8s.len()];
                let v = decode(encode(info.op, imm8, o, a, b));
                code.push(encode_evex(&lower(&v).instruction));
                expected.push(expected_disassembly(&v));
            }
        }
        // Spilling and vzeroupper
        for (reg, disp) in [(0u8, -0x1234), (17, 0x7fff_ffc0), (29, 64)] {
            for (opcode, text) in [
                (
                    0x7f,
                    format!(
                        "vmovdqu64 zmmword ptr [rdi {} {}], zmm{reg}",
                        if disp < 0 { '-' } else { '+' },
                        (disp as i64).abs()
                    ),
                ),
                (
                    0x6f,
                    format!(
                        "vmovdqu64 zmm{reg}, zmmword ptr [rdi {} {}]",
                        if disp < 0 { '-' } else { '+' },
                        (disp as i64).abs()
                    ),
                ),
            ] {
                code.push(encode_evex(
                    &EvexInstruction::rr(PF3, M0F, true, opcode, reg, 0).mem(RDI, disp),
                ));
                expected.push(text);
            }
        }
        code.push(VZEROUPPER.to_vec());
        expected.push("vzeroupper".to_string());
        // Memory operands with special base registers
        for (base, text) in [(RSP, "rsp"), (R12, "r12"), (RBP, "rbp"), (R13, "r13")] {
            code.push(encode_evex(
                &EvexInstruction::rr(PF3, M0F, true, 0x6f, 1, 0).mem(base, 0),
            ));
            expected.push(format!("vmovdqu64 zmm1, zmmword ptr [{text}]"));
        }
        let Some(disassembly) = llvm_disassemble(&code) else {
            eprintln!("skipping, llvm-mc not found");
            return;
        };
        assert_eq!(disassembly.len(), expected.len());
        for (actual, expected) in disassembly.iter().zip(expected.iter()) {
            assert_eq!(actual, expected);
        }
    }

    /// Every op has a lowering and only the memory ops translate an address
    #[test]
    fn test_lower_all_ops() {
        for info in OPS {
            let kind = info.kind;
            let imm8 = (0..=255).find(|i| info.imm8_is_valid(*i)).unwrap();
            let lowering = lower(&decode(encode(
                info.op,
                imm8,
                kind.uses_out() as u8,
                kind.uses_in0() as u8,
                kind.uses_in1() as u8,
            )));
            assert_eq!(
                lowering.memory.is_some(),
                matches!(kind, Kind::Ls | Kind::St) && info.op <= op::LDBC_Q,
                "{}",
                info.name
            );
        }
    }

    struct Context {
        remaining: u64,
        memory_mapping: MemoryMapping,
    }

    impl ContextObject for Context {
        fn consume(&mut self, amount: u64) {
            self.remaining = self.remaining.saturating_sub(amount);
        }
        fn get_remaining(&self) -> u64 {
            self.remaining
        }
        fn active_mapping_ptr(&mut self) -> std::ptr::NonNull<MemoryMapping> {
            std::ptr::NonNull::from_mut(&mut self.memory_mapping)
        }
    }

    /// In-bounds accesses of an aligned mapping never take the slow path
    #[test]
    fn test_inline_translation_fast_path() {
        if missing_host_feature().is_some() {
            return;
        }
        let ldxdw = |dst: u8, src: u8, off: i16| {
            ebpf::LD_DW_REG as u64 | ((dst | src << 4) as u64) << 8 | (off as u16 as u64) << 16
        };
        let stb = |dst: u8, off: i16| {
            ebpf::ST_B_IMM as u64 | (dst as u64) << 8 | (off as u16 as u64) << 16 | 0x7f << 32
        };
        let program = |offset: i16| -> Vec<u64> {
            vec![
                encode(op::LD, 0, 1, 0, 0),
                encode(op::ST, 0, 0, 1, 0),
                encode_with_offset(op::LDBC_D, 0, 2, 0, 0, 60),
                encode(op::LDBC_Q, 0, 3, 0, 0),
                ldxdw(0, 1, offset),
                stb(1, offset),
                ldxdw(4, 10, -8),
                ebpf::EXIT as u64,
            ]
        };
        for aligned_memory_mapping in [false, true] {
            for (offset, expected_slow_path_calls) in [(0, 0), (56, 0), (57, 1)] {
                let config = Config {
                    enable_vector_ops: true,
                    aligned_memory_mapping,
                    ..Config::default()
                };
                let bytes: Vec<u8> = program(offset)
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect();
                let loader = Arc::new(BuiltinProgram::new_loader(config.clone()));
                let executable = Executable::<Context>::from_text_bytes(
                    &bytes,
                    loader.clone(),
                    SBPFVersion::V3,
                    FunctionRegistry::default(),
                )
                .unwrap();
                executable
                    .verify::<crate::verifier::RequisiteVerifier>()
                    .unwrap();
                executable.jit_compile().unwrap();
                let mut stack =
                    AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(config.stack_size());
                let mut input = [0u8; 64];
                let regions = vec![
                    executable.get_ro_region(),
                    MemoryRegion::new(&raw mut *stack.as_slice_mut(), ebpf::MM_STACK_START),
                    MemoryRegion::new(&raw mut input, ebpf::MM_INPUT_START),
                ];
                let mut context = Context {
                    remaining: 100,
                    memory_mapping: unsafe {
                        MemoryMapping::new(regions, &config, SBPFVersion::V3).unwrap()
                    },
                };
                let mut vm = EbpfVm::new(loader, SBPFVersion::V3, &mut context, stack.len());
                vm.registers[1] = ebpf::MM_INPUT_START;
                SLOW_PATH_CALLS.with(|calls| calls.set(0));
                let (_, result) = vm.execute_program(
                    &executable,
                    &mut ExecutionMode::Jit,
                    &mut [CallFrame::default()],
                );
                let slow_path_calls = SLOW_PATH_CALLS.with(|calls| calls.get());
                if aligned_memory_mapping {
                    assert_eq!(slow_path_calls, expected_slow_path_calls, "{offset}");
                } else {
                    // Every access translates through the slow path, up to the faulting one
                    assert_eq!(
                        slow_path_calls,
                        if offset <= 56 { 7 } else { 5 },
                        "{offset}"
                    );
                }
                assert_eq!(result.is_ok(), offset <= 56, "{result:?}");
            }
        }
    }
}
