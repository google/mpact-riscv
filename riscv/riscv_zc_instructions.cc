// Copyright 2024 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "riscv/riscv_zc_instructions.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "mpact/sim/generic/data_buffer.h"
#include "mpact/sim/generic/instruction.h"
#include "mpact/sim/generic/type_helpers.h"
#include "riscv/riscv_instruction_helpers.h"
#include "riscv/riscv_register.h"
#include "riscv/riscv_state.h"

// This file implements the semantic functions for the Zcm* extensions.

namespace mpact::sim::riscv {

using ::mpact::sim::generic::Instruction;
using ::mpact::sim::generic::operator*;  // NOLINT: clang-tidy false positive.

namespace {

enum class ZCmpPopKind {
  kPop,
  kPopRet,
  kPopRetz,
};

template <typename UIntReg>
constexpr std::array<int, 16> StackAdjBase() {
  if constexpr (sizeof(UIntReg) == 4) {
    return {0, 0, 0, 0, 16, 16, 16, 16, 32, 32, 32, 32, 48, 48, 48, 64};
  } else {
    return {0, 0, 0, 0, 16, 16, 32, 32, 48, 48, 64, 64, 80, 80, 96, 112};
  }
}

template <typename RegType>
void ZCmpPush(const Instruction* inst) {
  using UIntReg =
      typename std::make_unsigned<typename RegType::ValueType>::type;
  auto* state = static_cast<RiscVState*>(inst->state());
  const int num_regs = inst->SourcesSize() - 3;
  const UIntReg sp = generic::GetInstructionSource<UIntReg>(inst, 0);
  const UIntReg byte_size = static_cast<UIntReg>(sizeof(UIntReg) * num_regs);
  const UIntReg start_address = sp - byte_size;
  const uint64_t arch_limit = std::min<uint64_t>(
      state->max_physical_address(), std::numeric_limits<UIntReg>::max());
  if (start_address > arch_limit ||
      (byte_size - 1) > (arch_limit - start_address)) {
    state->Trap(/*is_interrupt=*/false, start_address,
                *ExceptionCode::kStoreAccessFault, inst->address(), inst);
    return;
  }
  generic::DataBuffer* db = state->db_factory()->Allocate<UIntReg>(num_regs);
  auto db_span = db->Get<UIntReg>();
  // Get the register values and put them in the data buffer.
  for (int i = 0; i < num_regs; ++i) {
    db_span[i] = generic::GetInstructionSource<UIntReg>(inst, i + 3);
  }
  // Store the data buffer to memory.
  state->StoreMemory(inst, start_address, db);
  db->DecRef();
  // Compute the stack adjustment and new stack pointer.
  const UIntReg spimm6 = generic::GetInstructionSource<UIntReg>(inst, 1);
  const UIntReg rlist = generic::GetInstructionSource<UIntReg>(inst, 2);
  const UIntReg sp_adjustment = spimm6 + StackAdjBase<UIntReg>()[rlist];
  RiscVWriteReg<RegType, UIntReg>(inst, 0, sp - sp_adjustment);
}

// Pops the registers specified in [rlist], adjusts sp, optionally zeros a0, and
// optionally jumps to the popped ra (with bit 0 cleared per Zcmp spec).
// Traps atomically before committing sp / a0 / next_pc on access or alignment
// faults.
template <typename RegType>
void ZCmpPop(const Instruction* inst, ZCmpPopKind kind) {
  using UIntReg =
      typename std::make_unsigned<typename RegType::ValueType>::type;
  auto* state = static_cast<RiscVState*>(inst->state());
  int extra_dests = 1;  // x2.
  if (kind == ZCmpPopKind::kPopRet) {
    extra_dests = 2;  // x2 and next_pc.
  } else if (kind == ZCmpPopKind::kPopRetz) {
    extra_dests = 3;  // x2, x10, and next_pc.
  }
  const int size = inst->DestinationsSize() - extra_dests;
  // Compute the stack adjustment and load start address in UIntReg width.
  const UIntReg sp = generic::GetInstructionSource<UIntReg>(inst, 0);
  const UIntReg spimm6 = generic::GetInstructionSource<UIntReg>(inst, 1);
  const UIntReg rlist = generic::GetInstructionSource<UIntReg>(inst, 2);
  const UIntReg sp_adjustment = spimm6 + StackAdjBase<UIntReg>()[rlist];
  const UIntReg byte_size = static_cast<UIntReg>(sizeof(UIntReg) * size);
  const UIntReg start_address =
      static_cast<UIntReg>(sp + sp_adjustment) - byte_size;
  const uint64_t arch_limit = std::min<uint64_t>(
      state->max_physical_address(), std::numeric_limits<UIntReg>::max());
  if (start_address > arch_limit ||
      (byte_size - 1) > (arch_limit - start_address)) {
    state->Trap(/*is_interrupt=*/false, start_address,
                *ExceptionCode::kLoadAccessFault, inst->address(), inst);
    return;
  }
  generic::DataBuffer* db = state->db_factory()->Allocate<UIntReg>(size);
  state->LoadMemory(inst, start_address, db, nullptr, nullptr);
  auto db_span = db->Get<UIntReg>();
  // The first popped register in rlist is always x1 (ra).
  const UIntReg target = db_span[0] & ~UIntReg{1};
  if (kind != ZCmpPopKind::kPop &&
      state->IsInstructionAddressMisaligned(target)) {
    db->DecRef();
    state->Trap(/*is_interrupt=*/false, target,
                *ExceptionCode::kInstructionAddressMisaligned, inst->address(),
                inst);
    return;
  }
  for (int i = 0; i < size; ++i) {
    RiscVWriteReg<RegType, UIntReg>(inst, i, db_span[i]);
  }
  db->DecRef();
  // Write to the stack pointer register.
  RiscVWriteReg<RegType, UIntReg>(inst, size, sp + sp_adjustment);
  if (kind == ZCmpPopKind::kPopRetz) {
    RiscVWriteReg<RegType, UIntReg>(inst, size + 1, 0);
  }
  if (kind != ZCmpPopKind::kPop) {
    const int pc_dest_idx =
        (kind == ZCmpPopKind::kPopRetz) ? size + 2 : size + 1;
    auto* target_db = inst->Destination(pc_dest_idx)->AllocateDataBuffer();
    target_db->SetSubmit<UIntReg>(0, target);
    state->set_branch(true);
  }
}

template <typename RegType>
void ZCmpMvTwoRegs(const Instruction* inst) {
  using UIntReg =
      typename std::make_unsigned<typename RegType::ValueType>::type;
  RiscVWriteReg<RegType, UIntReg>(
      inst, 0, generic::GetInstructionSource<UIntReg>(inst, 0));
  RiscVWriteReg<RegType, UIntReg>(
      inst, 1, generic::GetInstructionSource<UIntReg>(inst, 1));
}

// Loads the jump-table entry and updates next_pc. Returns false without
// mutating architectural state if a trap is taken.
template <typename RegType>
bool ZCmtJtHelper(const Instruction* inst) {
  using UIntReg =
      typename std::make_unsigned<typename RegType::ValueType>::type;
  const UIntReg index = generic::GetInstructionSource<UIntReg>(inst, 0);
  auto* state = static_cast<RiscVState*>(inst->state());
  const uint64_t jvt_value = state->jvt()->AsUint64();
  if ((jvt_value & 0x3f) != 0) {
    state->Trap(/*is_interrupt=*/false, 0, *ExceptionCode::kIllegalInstruction,
                inst->address(), inst);
    return false;
  }
  const UIntReg entry_address =
      static_cast<UIntReg>(jvt_value & ~uint64_t{0x3f}) +
      static_cast<UIntReg>(index * sizeof(UIntReg));
  const uint64_t arch_limit = std::min<uint64_t>(
      state->max_physical_address(), std::numeric_limits<UIntReg>::max());
  if (entry_address > arch_limit ||
      (sizeof(UIntReg) - 1) > (arch_limit - entry_address)) {
    state->Trap(/*is_interrupt=*/false, entry_address,
                *ExceptionCode::kInstructionAccessFault, inst->address(), inst);
    return false;
  }
  generic::DataBuffer* db = state->db_factory()->Allocate<UIntReg>(1);
  state->LoadMemory(inst, entry_address, db, nullptr, nullptr);
  const UIntReg target_address = db->Get<UIntReg>(0) & ~UIntReg{1};
  db->DecRef();
  if (state->IsInstructionAddressMisaligned(target_address)) {
    state->Trap(/*is_interrupt=*/false, target_address,
                *ExceptionCode::kInstructionAddressMisaligned, inst->address(),
                inst);
    return false;
  }
  // Write the target address to the next pc operand.
  auto* target_db = inst->Destination(0)->AllocateDataBuffer();
  target_db->SetSubmit<UIntReg>(0, target_address);
  state->set_branch(true);
  return true;
}

template <typename RegType>
void ZCmtJalt(const Instruction* inst) {
  using UIntReg =
      typename std::make_unsigned<typename RegType::ValueType>::type;
  if (!ZCmtJtHelper<RegType>(inst)) return;
  // Write the return address to the x1 (ra) operand.
  RiscVWriteReg<RegType, UIntReg>(inst, 1, inst->address() + inst->size());
}

}  // namespace

namespace RV32 {

// Zcmp instructions.
void RiscVZCmpPush(const Instruction* inst) { ZCmpPush<RV32Register>(inst); }

void RiscVZCmpPop(const Instruction* inst) {
  ZCmpPop<RV32Register>(inst, ZCmpPopKind::kPop);
}

void RiscVZCmpPopRet(const Instruction* inst) {
  ZCmpPop<RV32Register>(inst, ZCmpPopKind::kPopRet);
}

void RiscVZCmpPopRetz(const Instruction* inst) {
  ZCmpPop<RV32Register>(inst, ZCmpPopKind::kPopRetz);
}

void RiscVZCmpMvTwoRegs(const Instruction* inst) {
  ZCmpMvTwoRegs<RV32Register>(inst);
}

// Zcmt instructions.
void RiscVZCmtJt(const Instruction* inst) { ZCmtJtHelper<RV32Register>(inst); }

void RiscVZCmtJalt(const Instruction* inst) { ZCmtJalt<RV32Register>(inst); }

}  // namespace RV32

namespace RV64 {

// Zcmp instructions.
void RiscVZCmpPush(const Instruction* inst) { ZCmpPush<RV64Register>(inst); }

void RiscVZCmpPop(const Instruction* inst) {
  ZCmpPop<RV64Register>(inst, ZCmpPopKind::kPop);
}

void RiscVZCmpPopRet(const Instruction* inst) {
  ZCmpPop<RV64Register>(inst, ZCmpPopKind::kPopRet);
}

void RiscVZCmpPopRetz(const Instruction* inst) {
  ZCmpPop<RV64Register>(inst, ZCmpPopKind::kPopRetz);
}

void RiscVZCmpMvTwoRegs(const Instruction* inst) {
  ZCmpMvTwoRegs<RV64Register>(inst);
}

// Zcmt instructions.
void RiscVZCmtJt(const Instruction* inst) { ZCmtJtHelper<RV64Register>(inst); }

void RiscVZCmtJalt(const Instruction* inst) { ZCmtJalt<RV64Register>(inst); }

}  // namespace RV64

}  // namespace mpact::sim::riscv
