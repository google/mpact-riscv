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

// This file adds operand getters for the Zc* extensions.

#ifndef THIRD_PARTY_MPACT_RISCV_RISCV_ZC_GETTERS_H_
#define THIRD_PARTY_MPACT_RISCV_RISCV_ZC_GETTERS_H_

#include <array>
#include <cstdint>
#include <vector>

#include "absl/strings/str_cat.h"
#include "mpact/sim/generic/immediate_operand.h"
#include "mpact/sim/generic/literal_operand.h"
#include "mpact/sim/generic/operand_interface.h"
#include "mpact/sim/generic/resource_operand_interface.h"
#include "mpact/sim/generic/type_helpers.h"
#include "riscv/riscv_encoding_common.h"
#include "riscv/riscv_getter_helpers.h"
#include "riscv/riscv_register_aliases.h"
#include "riscv/riscv_state.h"

namespace mpact::sim::riscv {
using ::mpact::sim::generic::DestinationOperandInterface;
using ::mpact::sim::generic::ImmediateOperand;
using ::mpact::sim::generic::IntLiteralOperand;
using ::mpact::sim::generic::operator*;  // NOLINT: clang-tidy false positive.
using ::mpact::sim::generic::ResourceOperandInterface;
using ::mpact::sim::generic::SourceOperandInterface;

using SourceOpIf = SourceOperandInterface;

// The following function adds source operand getters to the given getter map.
// The function uses the template parameters to get the correct enum type
// for the instruction set being decoded. The Extractors parameter is used to
// get the correct instruction format extractor for the instruction set. The
// IntRegister and FpRegister parameters are used to get the correct register
// types for the instruction set.

// Getters for Zca source operands (RV32/RV64-common subset).

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZcaSourceGetters(SourceOpGetterMap& getter_map,
                              RiscVEncodingCommon* common) {
  Insert(getter_map, *Enum::kC3rs1, [common]() {
    auto num = Extractors::CS::ExtractCsRs1(common->inst_word());
    return GetRegisterSourceOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, num),
        kXRegisterAliases[num]);
  });
  Insert(getter_map, *Enum::kC3rs2, [common]() {
    auto num = Extractors::CS::ExtractCsRs2(common->inst_word());
    return GetRegisterSourceOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, num),
        kXRegisterAliases[num]);
  });
  Insert(getter_map, *Enum::kRd, [common]() -> SourceOperandInterface* {
    auto num = Extractors::CI::ExtractRd(common->inst_word());
    if (num == 0) return new generic::IntLiteralOperand<0>({1});
    return GetRegisterSourceOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, num),
        kXRegisterAliases[num]);
  });
  Insert(getter_map, *Enum::kCrs1, [common]() {
    auto num = Extractors::CR::ExtractRs1(common->inst_word());
    return GetRegisterSourceOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, num),
        kXRegisterAliases[num]);
  });
  Insert(getter_map, *Enum::kCrs2, [common]() -> SourceOperandInterface* {
    auto num = Extractors::CR::ExtractRs2(common->inst_word());
    if (num == 0) return new generic::IntLiteralOperand<0>({1});
    return GetRegisterSourceOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, num),
        kXRegisterAliases[num]);
  });
  Insert(getter_map, *Enum::kICbImm8, [common]() {
    return new ImmediateOperand<int32_t>(
        Extractors::Inst16Format::ExtractBimm(common->inst_word()));
  });
  Insert(getter_map, *Enum::kICiImm6, [common]() {
    return new ImmediateOperand<int32_t>(
        Extractors::CI::ExtractImm6(common->inst_word()));
  });
  Insert(getter_map, *Enum::kICiImm612, [common]() {
    return new ImmediateOperand<int32_t>(
        Extractors::Inst16Format::ExtractImm18(common->inst_word()));
  });
  Insert(getter_map, *Enum::kICiImm6x16, [common]() {
    return new generic::ImmediateOperand<int32_t>(
        Extractors::Inst16Format::ExtractCiImm10(common->inst_word()));
  });
  Insert(getter_map, *Enum::kICiUimm6, [common]() {
    return new ImmediateOperand<uint32_t>(
        Extractors::Inst16Format::ExtractUimm6(common->inst_word()));
  });
  Insert(getter_map, *Enum::kICiUimm6x4, [common]() -> SourceOperandInterface* {
    return new ImmediateOperand<uint32_t>(
        Extractors::Inst16Format::ExtractCiImmW(common->inst_word()));
  });
  Insert(getter_map, *Enum::kICiwUimm8x4, [common]() {
    return new ImmediateOperand<uint32_t>(
        Extractors::Inst16Format::ExtractCiwImm10(common->inst_word()));
  });
  Insert(getter_map, *Enum::kICjImm11, [common]() {
    return new ImmediateOperand<int32_t>(
        Extractors::Inst16Format::ExtractJimm(common->inst_word()));
  });
  Insert(getter_map, *Enum::kIClUimm5x4, [common]() {
    return new ImmediateOperand<uint32_t>(
        Extractors::Inst16Format::ExtractClImmW(common->inst_word()));
  });
  Insert(getter_map, *Enum::kICssUimm6x4,
         [common]() -> SourceOperandInterface* {
           return new ImmediateOperand<uint32_t>(
               Extractors::Inst16Format::ExtractCssImmW(common->inst_word()));
         });
  Insert(getter_map, *Enum::kX0,
         []() { return new generic::IntLiteralOperand<0>({1}); });
  Insert(getter_map, *Enum::kX2, [common]() {
    return GetRegisterSourceOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, 2),
        kXRegisterAliases[2]);
  });
}

// Getters for doubleword-scaled Zc* immediate operands shared by Zca64 and Zcd.

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZcDoublewordImmSourceGetters(SourceOpGetterMap& getter_map,
                                          RiscVEncodingCommon* common) {
  Insert(getter_map, *Enum::kICiUimm6x8, [common]() {
    return new ImmediateOperand<uint32_t>(
        Extractors::Inst16Format::ExtractCiImmD(common->inst_word()));
  });
  Insert(getter_map, *Enum::kIClUimm5x8, [common]() {
    return new ImmediateOperand<uint32_t>(
        Extractors::Inst16Format::ExtractClImmD(common->inst_word()));
  });
  Insert(getter_map, *Enum::kICssUimm6x8, [common]() {
    return new ImmediateOperand<uint32_t>(
        Extractors::Inst16Format::ExtractCssImmD(common->inst_word()));
  });
}

// Getters for RV64 Zca source operands.

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZca64SourceGetters(SourceOpGetterMap& getter_map,
                                RiscVEncodingCommon* common) {
  AddRiscVZcaSourceGetters<Enum, Extractors, IntRegister, FpRegister>(
      getter_map, common);
  AddRiscVZcDoublewordImmSourceGetters<Enum, Extractors, IntRegister,
                                       FpRegister>(getter_map, common);
}

// Getters for Zca destination operands.

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZcaDestGetters(DestOpGetterMap& getter_map,
                            RiscVEncodingCommon* common) {
  Insert(getter_map, *Enum::kC3rd, [common](int latency) {
    int num = Extractors::CL::ExtractClRd(common->inst_word());
    return GetRegisterDestinationOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, num), latency,
        kXRegisterAliases[num]);
  });
  Insert(getter_map, *Enum::kC3rs1, [common](int latency) {
    int num = Extractors::CL::ExtractClRs1(common->inst_word());
    return GetRegisterDestinationOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, num), latency,
        kXRegisterAliases[num]);
  });
  Insert(getter_map, *Enum::kNextPc, [common](int latency) {
    return GetRegisterDestinationOp<IntRegister>(common->state(),
                                                 RiscVState::kPcName, latency);
  });
  Insert(getter_map, *Enum::kRd,
         [common](int latency) -> DestinationOperandInterface* {
           int num = Extractors::CI::ExtractRd(common->inst_word());
           if (num == 0) {
             return GetRegisterDestinationOp<IntRegister>(
                 common->state(), "X0Dest", 0, kXRegisterAliases[0]);
           }
           return GetRegisterDestinationOp<IntRegister>(
               common->state(), absl::StrCat(RiscVState::kXregPrefix, num),
               latency, kXRegisterAliases[num]);
         });
  Insert(getter_map, *Enum::kX0, [common](int latency) {
    return GetRegisterDestinationOp<IntRegister>(common->state(), "X0Dest", 0,
                                                 kXRegisterAliases[0]);
  });
  Insert(getter_map, *Enum::kX1, [common](int latency) {
    return GetRegisterDestinationOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, 1), latency,
        kXRegisterAliases[1]);
  });
  Insert(getter_map, *Enum::kX2, [common](int latency) {
    return GetRegisterDestinationOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, 2), latency,
        kXRegisterAliases[2]);
  });
}

// Getters for Zcb source operands (not covered in Zca).

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZcbSourceGetters(SourceOpGetterMap& getter_map,
                              RiscVEncodingCommon* common) {
  Insert(getter_map, *Enum::kUimm2b, [common]() {
    auto num = Extractors::CLB::ExtractUimm2(common->inst_word());
    return new ImmediateOperand<uint32_t>(num);
  });
  Insert(getter_map, *Enum::kUimm2h, [common]() {
    auto num = Extractors::CLH::ExtractUimm2(common->inst_word());
    return new ImmediateOperand<uint32_t>(num);
  });
}

// Getters for Zcb destination operands (not covered in Zca).

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZcbDestGetters(DestOpGetterMap& getter_map,
                            RiscVEncodingCommon* common) {
  // Empty.
  // Zcb destination operands are already registered by
  // `AddRiscVZcaDestGetters`. Retained for API symmetry with other extension
  // getter helpers.
}

// Getters for Zcf source operands (not covered in Zca).

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZcfSourceGetters(SourceOpGetterMap& getter_map,
                              RiscVEncodingCommon* common) {
  Insert(getter_map, *Enum::kC3frs2, [common]() {
    auto num = Extractors::CS::ExtractCsRs2(common->inst_word());
    return GetRegisterSourceOp<FpRegister>(
        common->state(), absl::StrCat(RiscVState::kFregPrefix, num),
        kFRegisterAliases[num]);
  });
  Insert(getter_map, *Enum::kCfrs2, [common]() {
    auto num = Extractors::CR::ExtractRs2(common->inst_word());
    return GetRegisterSourceOp<FpRegister>(
        common->state(), absl::StrCat(RiscVState::kFregPrefix, num),
        kFRegisterAliases[num]);
  });
}

// Getters for Zcf destination operands (not covered in Zca).

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZcfDestGetters(DestOpGetterMap& getter_map,
                            RiscVEncodingCommon* common) {
  Insert(getter_map, *Enum::kC3frd, [common](int latency) {
    int num = Extractors::CL::ExtractClRd(common->inst_word());
    return GetRegisterDestinationOp<FpRegister>(
        common->state(), absl::StrCat(RiscVState::kFregPrefix, num), latency,
        kFRegisterAliases[num]);
  });
}

// Getters for Zcd source operands (not covered in Zca64).
// RV32 `Zca` + `Zcd` callers should also invoke
// `AddRiscVZcDoublewordImmSourceGetters` once (while RV64 `Zca64` + `Zcd`
// callers already get `*x8` from `AddRiscVZca64SourceGetters`).

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZcdSourceGetters(SourceOpGetterMap& getter_map,
                              RiscVEncodingCommon* common) {
  Insert(getter_map, *Enum::kC3drs2, [common]() {
    auto num = Extractors::CS::ExtractCsRs2(common->inst_word());
    return GetRegisterSourceOp<FpRegister>(
        common->state(), absl::StrCat(RiscVState::kFregPrefix, num),
        kFRegisterAliases[num]);
  });
  Insert(getter_map, *Enum::kCdrs2, [common]() {
    auto num = Extractors::CR::ExtractRs2(common->inst_word());
    return GetRegisterSourceOp<FpRegister>(
        common->state(), absl::StrCat(RiscVState::kFregPrefix, num),
        kFRegisterAliases[num]);
  });
}

// Getters for Zcd destination operands (not covered in Zca).

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZcdDestGetters(DestOpGetterMap& getter_map,
                            RiscVEncodingCommon* common) {
  Insert(getter_map, *Enum::kC3drd, [common](int latency) {
    int num = Extractors::CL::ExtractClRd(common->inst_word());
    return GetRegisterDestinationOp<FpRegister>(
        common->state(), absl::StrCat(RiscVState::kFregPrefix, num), latency,
        kFRegisterAliases[num]);
  });
}

// The following table maps Zcmp Sreg alias register numbers to Xreg numbers.
constexpr int kSRegToXRegMap[8] = {8, 9, 18, 19, 20, 21, 22, 23};

// Ordered Xreg numbers expanded from Zcmp rlist (4..15).
inline constexpr std::array<int, 13> kZcmpRlistRegs = {
    1, 8, 9, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27};

// Getters for Zcmp source operands (not covered in Zca).

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZcmpSourceGetters(SourceOpGetterMap& getter_map,
                               RiscVEncodingCommon* common) {
  Insert(getter_map, *Enum::kRlist, [common]() {
    return new ImmediateOperand<uint32_t>(
        Extractors::CMPP::ExtractRlist(common->inst_word()));
  });
  Insert(getter_map, *Enum::kSpimm6, [common]() {
    return new ImmediateOperand<uint32_t>(
        Extractors::CMPP::ExtractSpimm6(common->inst_word()));
  });
  Insert(getter_map, *Enum::kSreg1, [common]() {
    int num =
        kSRegToXRegMap[Extractors::CMMV::ExtractRs1p(common->inst_word())];
    return GetRegisterSourceOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, num),
        kXRegisterAliases[num]);
  });
  Insert(getter_map, *Enum::kSreg2, [common]() {
    int num =
        kSRegToXRegMap[Extractors::CMMV::ExtractRs2p(common->inst_word())];
    return GetRegisterSourceOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, num),
        kXRegisterAliases[num]);
  });
  Insert(getter_map, *Enum::kX10, [common]() {
    return GetRegisterSourceOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, 10),
        kXRegisterAliases[10]);
  });
  Insert(getter_map, *Enum::kX11, [common]() {
    return GetRegisterSourceOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, 11),
        kXRegisterAliases[11]);
  });
}

// Getters for Zcmp destination operands (not covered in Zca).

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZcmpDestGetters(DestOpGetterMap& getter_map,
                             RiscVEncodingCommon* common) {
  Insert(getter_map, *Enum::kSreg1, [common](int latency) {
    int num =
        kSRegToXRegMap[Extractors::CMMV::ExtractRs1p(common->inst_word())];
    return GetRegisterDestinationOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, num), latency,
        kXRegisterAliases[num]);
  });
  Insert(getter_map, *Enum::kSreg2, [common](int latency) {
    int num =
        kSRegToXRegMap[Extractors::CMMV::ExtractRs2p(common->inst_word())];
    return GetRegisterDestinationOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, num), latency,
        kXRegisterAliases[num]);
  });
  Insert(getter_map, *Enum::kX10, [common](int latency) {
    return GetRegisterDestinationOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, 10), latency,
        kXRegisterAliases[10]);
  });
  Insert(getter_map, *Enum::kX11, [common](int latency) {
    return GetRegisterDestinationOp<IntRegister>(
        common->state(), absl::StrCat(RiscVState::kXregPrefix, 11), latency,
        kXRegisterAliases[11]);
  });
}

// Getters for Zcmp list source operands.

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZcmpListSourceGetters(ListSourceOpGetterMap& getter_map,
                                   RiscVEncodingCommon* common) {
  Insert(getter_map, *Enum::kRlist, [common]() {
    std::vector<SourceOperandInterface*> result;
    const int rlist = Extractors::CMPP::ExtractRlist(common->inst_word());
    if (rlist < 4 || rlist > 15) return result;
    const int count = (rlist == 15) ? 13 : (rlist - 3);
    result.reserve(count);
    for (int i = 0; i < count; ++i) {
      const int reg_num = kZcmpRlistRegs[i];
      result.push_back(GetRegisterSourceOp<IntRegister>(
          common->state(), absl::StrCat(RiscVState::kXregPrefix, reg_num),
          kXRegisterAliases[reg_num]));
    }
    return result;
  });
}

// Getters for Zcmp list destination operands.

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZcmpListDestGetters(ListDestOpGetterMap& getter_map,
                                 RiscVEncodingCommon* common) {
  Insert(getter_map, *Enum::kRlist, [common](const std::vector<int>& latency) {
    std::vector<DestinationOperandInterface*> result;
    const int rlist = Extractors::CMPP::ExtractRlist(common->inst_word());
    if (rlist < 4 || rlist > 15) return result;
    const int count = (rlist == 15) ? 13 : (rlist - 3);
    result.reserve(count);
    for (int i = 0; i < count; ++i) {
      const int reg_num = kZcmpRlistRegs[i];
      const int lat = latency.empty() ? 0 : latency[i % latency.size()];
      result.push_back(GetRegisterDestinationOp<IntRegister>(
          common->state(), absl::StrCat(RiscVState::kXregPrefix, reg_num), lat,
          kXRegisterAliases[reg_num]));
    }
    return result;
  });
}

template <typename Enum, typename Extractors, typename IntRegister,
          typename FpRegister>
void AddRiscVZcmtSourceGetters(SourceOpGetterMap& getter_map,
                               RiscVEncodingCommon* common) {
  Insert(getter_map, *Enum::kIndex, [common]() {
    int num = Extractors::CMJT::ExtractIndex(common->inst_word());
    return new ImmediateOperand<uint32_t>(num);
  });
}

}  // namespace mpact::sim::riscv

#endif  // THIRD_PARTY_MPACT_RISCV_RISCV_ZC_GETTERS_H_
