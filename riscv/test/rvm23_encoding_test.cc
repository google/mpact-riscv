// Copyright 2026 Google LLC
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

#include <cstdint>

#include "googlemock/include/gmock/gmock.h"  // IWYU pragma: keep
#include "googletest/include/gtest/gtest.h"
#include "mpact/sim/generic/simple_resource.h"
#include "mpact/sim/util/memory/flat_demand_memory.h"
#include "riscv/riscv_encoding_common.h"
#include "riscv/riscv_getter_helpers.h"
#include "riscv/riscv_register.h"
#include "riscv/riscv_state.h"
#include "riscv/riscv_zc_getters.h"
#include "riscv/rvm23_bin_decoder.h"
#include "riscv/rvm23_enums.h"

namespace {

using ::mpact::sim::generic::SimpleResourcePool;
using ::mpact::sim::riscv::AddRiscVZcaSourceGetters;
using ::mpact::sim::riscv::AddRiscVZcbSourceGetters;
using ::mpact::sim::riscv::AddRiscVZcfSourceGetters;
using ::mpact::sim::riscv::AddRiscVZcmpSourceGetters;
using ::mpact::sim::riscv::AddRiscVZcmtSourceGetters;
using ::mpact::sim::riscv::RiscVEncodingCommon;
using ::mpact::sim::riscv::RiscVState;
using ::mpact::sim::riscv::RiscVXlen;
using ::mpact::sim::riscv::RV32Register;
using ::mpact::sim::riscv::RVFpRegister;
using ::mpact::sim::riscv::SourceOpGetterMap;
using ::mpact::sim::riscv::rvm23::DecodeRVM23Inst16;
using ::mpact::sim::riscv::rvm23::DecodeRVM23Inst32;
using ::mpact::sim::riscv::rvm23::Extractors;
using ::mpact::sim::riscv::rvm23::OpcodeEnum;
using ::mpact::sim::riscv::rvm23::SourceOpEnum;
using ::mpact::sim::util::FlatDemandMemory;

// Base RV32G instructions.
constexpr uint32_t kAdd = 0b0000000'00011'00010'000'00001'0110011;
constexpr uint32_t kLui = 0b00000000000000000001'00001'0110111;

// Zbb instructions.
constexpr uint32_t kAndn = 0b0100000'00011'00010'111'00001'0110011;

// Zicond instructions.
constexpr uint32_t kCzeroEqz = 0b0000111'00011'00010'101'00001'0110011;

// 16-bit compressed instructions.
constexpr uint16_t kCnop = 0x0001;
// RV32 Zca: c.jal 0 -> func3=001, imm11=0, op=01.
constexpr uint16_t kCjal = 0x2001;
// RV32 Zca shifts: c.srli x8, 1 (bit12=0) vs shamt=32 (bit12=1, reserved).
constexpr uint16_t kCsrliShamt1 = 0x8005;
constexpr uint16_t kCsrliShamt32 = 0x9001;
constexpr uint16_t kCsraiShamt1 = 0x8405;
constexpr uint16_t kCsraiShamt32 = 0x9401;
// RV32 Zca c.slli x1, 1 (bit12=0) vs shamt=32 (bit12=1, reserved).
constexpr uint16_t kCslliShamt1 = 0x0086;
constexpr uint16_t kCslliShamt32 = 0x1082;
// Reserved Zca encodings: nzimm == 0 for c.addi16sp and c.lui (even rd=x4
// avoids the Zcmop c.mop.n encodings at odd rd in 1..15).
constexpr uint16_t kCaddi16spZero = 0x6101;
constexpr uint16_t kCluiZero = 0x6201;

TEST(RVM23EncodingTest, Decode32BitBaseAndExtensions) {
  EXPECT_EQ(DecodeRVM23Inst32(kAdd), OpcodeEnum::kAdd);
  EXPECT_EQ(DecodeRVM23Inst32(kLui), OpcodeEnum::kLui);
  EXPECT_EQ(DecodeRVM23Inst32(kAndn), OpcodeEnum::kAndn);
  EXPECT_EQ(DecodeRVM23Inst32(kCzeroEqz), OpcodeEnum::kCzeroEqz);
}

TEST(RVM23EncodingTest, Decode16BitCompressed) {
  EXPECT_EQ(DecodeRVM23Inst16(kCnop), OpcodeEnum::kCnop);
  EXPECT_EQ(DecodeRVM23Inst16(kCjal), OpcodeEnum::kCjal);
  EXPECT_EQ(DecodeRVM23Inst16(kCsrliShamt1), OpcodeEnum::kCsrli);
  EXPECT_EQ(DecodeRVM23Inst16(kCsrliShamt32), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRVM23Inst16(kCsraiShamt1), OpcodeEnum::kCsrai);
  EXPECT_EQ(DecodeRVM23Inst16(kCsraiShamt32), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRVM23Inst16(kCslliShamt1), OpcodeEnum::kCslli);
  EXPECT_EQ(DecodeRVM23Inst16(kCslliShamt32), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRVM23Inst16(kCaddi16spZero), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRVM23Inst16(kCluiZero), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRVM23Inst16(0x0000), OpcodeEnum::kNone);
}

TEST(RVM23EncodingTest, DecodeZcmopAndZcaSharedEncodingSpace) {
  // Zcmop c.mop.1 (func4=0110, num=1, zero5=0, op=01).
  constexpr uint16_t kCmop1 = 0x6081;
  // Zca c.addi16sp 16 (func3=011, imm1=0, rd=x2, imm5=10000, op=01).
  constexpr uint16_t kCaddi16sp16 = 0x6141;
  // Zca c.lui x1 with bit 12 set (func3=011, imm1=1, rd=x1, imm5=0, op=01).
  constexpr uint16_t kCluiX1Bit12 = 0x7081;

  EXPECT_EQ(DecodeRVM23Inst16(kCmop1), OpcodeEnum::kCMop1);
  EXPECT_EQ(DecodeRVM23Inst16(kCaddi16sp16), OpcodeEnum::kCaddi16sp);
  EXPECT_EQ(DecodeRVM23Inst16(kCluiX1Bit12), OpcodeEnum::kClui);
}

TEST(RVM23EncodingTest, Decode16BitZcaHintsAndReserved) {
  // RV32 shift-by-zero HINTs.
  EXPECT_EQ(DecodeRVM23Inst16(0x8001), OpcodeEnum::kCsrliHint);
  EXPECT_EQ(DecodeRVM23Inst16(0x8401), OpcodeEnum::kCsraiHint);
  EXPECT_EQ(DecodeRVM23Inst16(0x0082), OpcodeEnum::kCslliShamt0Hint);
  EXPECT_EQ(DecodeRVM23Inst16(0x0002), OpcodeEnum::kCslliShamt0Hint);

  // Representative RV32 Zca HINTs and Zihintntl preservation.
  EXPECT_EQ(DecodeRVM23Inst16(0x0005), OpcodeEnum::kCnopHint);
  EXPECT_EQ(DecodeRVM23Inst16(0x0081), OpcodeEnum::kCaddiHint);
  EXPECT_EQ(DecodeRVM23Inst16(0x4005), OpcodeEnum::kCliHint);
  EXPECT_EQ(DecodeRVM23Inst16(0x6005), OpcodeEnum::kCluiHint);
  EXPECT_EQ(DecodeRVM23Inst16(0x8006), OpcodeEnum::kCmvHint);
  EXPECT_EQ(DecodeRVM23Inst16(0x9006), OpcodeEnum::kCaddHint);
  EXPECT_EQ(DecodeRVM23Inst16(0x0006), OpcodeEnum::kCslliHint);
  EXPECT_EQ(DecodeRVM23Inst16(0x900a), OpcodeEnum::kCNtlP1);

  // RV32 imm1 == 1 shifts (including rd == x0) and reserved encodings stay
  // kNone.
  EXPECT_EQ(DecodeRVM23Inst16(0x1002), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRVM23Inst16(0x9001), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRVM23Inst16(0x9401), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRVM23Inst16(0x6001), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRVM23Inst16(0x8002), OpcodeEnum::kNone);
}

TEST(RVM23EncodingTest, ZcaSourceGettersCompileForRvm23WithoutZcd) {
  class StubCommon : public RiscVEncodingCommon {
   public:
    explicit StubCommon(RiscVState* state) : state_(state) {}
    RiscVState* state() const override { return state_; }
    SimpleResourcePool* resource_pool() override { return nullptr; }
    uint32_t inst_word() const override { return 0; }

   private:
    RiscVState* state_;
  };

  FlatDemandMemory memory;
  RiscVState state("rvm23_getters_test", RiscVXlen::RV32, &memory);
  StubCommon common(&state);
  SourceOpGetterMap getters;
  AddRiscVZcaSourceGetters<SourceOpEnum, Extractors, RV32Register,
                           RVFpRegister>(getters, &common);
  EXPECT_EQ(getters.size(), 17);
  AddRiscVZcbSourceGetters<SourceOpEnum, Extractors, RV32Register,
                           RVFpRegister>(getters, &common);
  AddRiscVZcfSourceGetters<SourceOpEnum, Extractors, RV32Register,
                           RVFpRegister>(getters, &common);
  AddRiscVZcmpSourceGetters<SourceOpEnum, Extractors, RV32Register,
                            RVFpRegister>(getters, &common);
  AddRiscVZcmtSourceGetters<SourceOpEnum, Extractors, RV32Register,
                            RVFpRegister>(getters, &common);
  EXPECT_EQ(getters.size(), 17 + 2 + 2 + 6 + 1);
}

}  // namespace
