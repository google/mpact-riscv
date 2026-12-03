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

// Binary decoding, operand getter, and end-to-end execution tests for RV64 Zce
// (Zca, Zcb, Zcmp, and Zcmt).

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/strings/string_view.h"
#include "googlemock/include/gmock/gmock.h"  // IWYU pragma: keep
#include "googletest/include/gtest/gtest.h"
#include "mpact/sim/generic/arch_state.h"
#include "mpact/sim/generic/data_buffer.h"
#include "mpact/sim/generic/instruction.h"
#include "mpact/sim/generic/operand_interface.h"
#include "mpact/sim/generic/resource_operand_interface.h"
#include "mpact/sim/generic/simple_resource.h"
#include "mpact/sim/generic/type_helpers.h"
#include "mpact/sim/util/memory/flat_demand_memory.h"
#include "riscv/riscv_encoding_common.h"
#include "riscv/riscv_getter_helpers.h"
#include "riscv/riscv_register.h"
#include "riscv/riscv_state.h"
#include "riscv/riscv_zc64_bin_decoder.h"
#include "riscv/riscv_zc64_decoder.h"
#include "riscv/riscv_zc64_enums.h"
#include "riscv/riscv_zc_getters.h"

namespace {

using ::mpact::sim::generic::DataBuffer;
using ::mpact::sim::generic::DestinationOperandInterface;
using ::mpact::sim::generic::Instruction;
using ::mpact::sim::generic::operator*;  // NOLINT: clang-tidy false positive.
using ::mpact::sim::generic::PredicateOperandInterface;
using ::mpact::sim::generic::ResourceOperandInterface;
using ::mpact::sim::generic::SimpleResourcePool;
using ::mpact::sim::generic::SourceOperandInterface;
using ::mpact::sim::riscv::AddRiscVZca64SourceGetters;
using ::mpact::sim::riscv::AddRiscVZcaDestGetters;
using ::mpact::sim::riscv::AddRiscVZcaSourceGetters;
using ::mpact::sim::riscv::AddRiscVZcbDestGetters;
using ::mpact::sim::riscv::AddRiscVZcbSourceGetters;
using ::mpact::sim::riscv::AddRiscVZcdDestGetters;
using ::mpact::sim::riscv::AddRiscVZcDoublewordImmSourceGetters;
using ::mpact::sim::riscv::AddRiscVZcdSourceGetters;
using ::mpact::sim::riscv::AddRiscVZcfDestGetters;
using ::mpact::sim::riscv::AddRiscVZcfSourceGetters;
using ::mpact::sim::riscv::AddRiscVZcmpDestGetters;
using ::mpact::sim::riscv::AddRiscVZcmpListDestGetters;
using ::mpact::sim::riscv::AddRiscVZcmpListSourceGetters;
using ::mpact::sim::riscv::AddRiscVZcmpSourceGetters;
using ::mpact::sim::riscv::AddRiscVZcmtSourceGetters;
using ::mpact::sim::riscv::DestOpGetterMap;
using ::mpact::sim::riscv::ExceptionCode;
using ::mpact::sim::riscv::ListDestOpGetterMap;
using ::mpact::sim::riscv::ListSourceOpGetterMap;
using ::mpact::sim::riscv::RiscVEncodingCommon;
using ::mpact::sim::riscv::RiscVState;
using ::mpact::sim::riscv::RiscVXlen;
using ::mpact::sim::riscv::RV32Register;
using ::mpact::sim::riscv::RV64Register;
using ::mpact::sim::riscv::RVFpRegister;
using ::mpact::sim::riscv::SourceOpGetterMap;
using ::mpact::sim::riscv::zce64::ComplexResourceEnum;
using ::mpact::sim::riscv::zce64::DecodeRiscVZce64Inst16;
using ::mpact::sim::riscv::zce64::DestOpEnum;
using ::mpact::sim::riscv::zce64::Extractors;
using ::mpact::sim::riscv::zce64::ListDestOpEnum;
using ::mpact::sim::riscv::zce64::ListSourceOpEnum;
using ::mpact::sim::riscv::zce64::OpcodeEnum;
using ::mpact::sim::riscv::zce64::PredOpEnum;
using ::mpact::sim::riscv::zce64::RiscVZce64EncodingBase;
using ::mpact::sim::riscv::zce64::RiscVZce64InstructionSet;
using ::mpact::sim::riscv::zce64::RiscVZce64InstructionSetFactory;
using ::mpact::sim::riscv::zce64::RiscvZce64Slot;
using ::mpact::sim::riscv::zce64::SimpleResourceVector;
using ::mpact::sim::riscv::zce64::SlotEnum;
using ::mpact::sim::riscv::zce64::SourceOpEnum;
using ::mpact::sim::util::FlatDemandMemory;

// RV64 Zca encodings.
constexpr uint16_t kCnop = 0x0001;
constexpr uint16_t kCsrliX8Shamt32 = 0x9001;
constexpr uint16_t kCsraiX9Shamt63 = 0x94fd;
constexpr uint16_t kCslliX10Shamt33 = 0x1506;
constexpr uint16_t kCaddiwX10Neg1 = 0x357d;
constexpr uint16_t kCaddiwX10Zero = 0x2501;
constexpr uint16_t kCaddiwX0Reserved = 0x2005;
constexpr uint16_t kCaddiX10Plus5 = 0x0515;
constexpr uint16_t kCliX10Neg1 = 0x557d;
constexpr uint16_t kCaddi16spPlus16 = 0x6141;
constexpr uint16_t kCaddi4spnX8Plus4 = 0x0040;
constexpr uint16_t kCandiX8Mask15 = 0x883d;
constexpr uint16_t kCldX9Off8X8 = 0x6404;
constexpr uint16_t kCsdX9Off16X8 = 0xe804;
constexpr uint16_t kClwX9Off12X8 = 0x4444;
constexpr uint16_t kCswX9Off12X8 = 0xc444;
constexpr uint16_t kCldspX10Off8 = 0x6522;
constexpr uint16_t kCsdspX0Off16 = 0xe802;
constexpr uint16_t kCsdspX11Off16 = 0xe82e;
constexpr uint16_t kClwspX10Off8 = 0x4522;
constexpr uint16_t kCswspX11Off4 = 0xc22e;
constexpr uint16_t kCaddwX8X9 = 0x9c25;
constexpr uint16_t kCsubwX8X9 = 0x9c05;
constexpr uint16_t kCandX8X9 = 0x8c65;
constexpr uint16_t kCorX8X9 = 0x8c45;
constexpr uint16_t kCxorX8X9 = 0x8c25;
constexpr uint16_t kCsubX8X9 = 0x8c05;
constexpr uint16_t kCmvX10X11 = 0x852e;
constexpr uint16_t kCaddX10X11 = 0x952e;
constexpr uint16_t kCjPlus4 = 0xa011;
constexpr uint16_t kCjrX10 = 0x8502;
constexpr uint16_t kCjalrX10 = 0x9502;
constexpr uint16_t kCbeqzX8Plus4 = 0xc011;
constexpr uint16_t kCbnezX9Plus4 = 0xe091;
constexpr uint16_t kCebreak = 0x9002;
constexpr uint16_t kCluiX10Imm1 = 0x6505;

// Reserved / excluded encodings (must decode to kNone).
constexpr uint16_t kCluiX0Zero = 0x6001;
constexpr uint16_t kCaddi16spZero = 0x6101;
constexpr uint16_t kCluiZero = 0x6081;
constexpr uint16_t kCjrX0Reserved = 0x8002;
constexpr uint16_t kCldspRdZero = 0x6002;
constexpr uint16_t kCfldExcluded = 0x2000;
constexpr uint16_t kCfsdExcluded = 0xa000;
constexpr uint16_t kCfldspExcluded = 0x2002;
// func6=0b101'001, op=0b10 falls in c.fsdsp space outside Zcmp/Zcmt.
constexpr uint16_t kCfsdspUnallocExcluded = 0xa402;

// Zca HINT encodings (shift-by-zero, rd/rs1 == 0, imm == 0).
constexpr uint16_t kCslliShamtZero = 0x0082;
constexpr uint16_t kCslliX0ShamtZero = 0x0002;
constexpr uint16_t kCsrliShamtZero = 0x8001;
constexpr uint16_t kCsraiShamtZero = 0x8401;
constexpr uint16_t kCslliX0Shamt1 = 0x0006;
constexpr uint16_t kCnopHint = 0x0005;
constexpr uint16_t kCaddiHint = 0x0081;
constexpr uint16_t kCliHint = 0x4005;
constexpr uint16_t kCluiHint = 0x6005;
constexpr uint16_t kCmvHint = 0x8006;
constexpr uint16_t kCaddHint = 0x9006;
constexpr uint16_t kCaddNtlHint = 0x900a;

// Zcb encodings.
// c.lbu: bit 6 = uimm[0], bit 5 = uimm[1].
constexpr uint16_t kClbuX9Off1X8 = 0x8044;
constexpr uint16_t kClbuX9Off2X8 = 0x8024;
constexpr uint16_t kCsbX9Off1X8 = 0x8844;
constexpr uint16_t kCsbX9Off2X8 = 0x8824;
constexpr uint16_t kClhuX9Off2X8 = 0x8424;
constexpr uint16_t kClhX9Off0X8 = 0x8444;
constexpr uint16_t kCshX9Off2X8 = 0x8c24;
constexpr uint16_t kCzextbX9 = 0x9ce1;
constexpr uint16_t kCsextbX9 = 0x9ce5;
constexpr uint16_t kCzexthX9 = 0x9ce9;
constexpr uint16_t kCsexthX9 = 0x9ced;
constexpr uint16_t kCzextwX9 = 0x9cf1;
constexpr uint16_t kCnotX9 = 0x9cf5;
constexpr uint16_t kCmulX9X10 = 0x9cc9;

// Zcmp encodings.
constexpr uint16_t kCmPushRlist6Spimm1 = 0xb866;
constexpr uint16_t kCmPushRlist15Spimm3 = 0xb8fe;
constexpr uint16_t kCmPushRlist3Reserved = 0xb832;
constexpr uint16_t kCmPopRlist5Spimm1 = 0xba56;
constexpr uint16_t kCmPopretRlist4Spimm0 = 0xbe42;
constexpr uint16_t kCmPopretzRlist15Spimm3 = 0xbcfe;
constexpr uint16_t kCmMvsa01S0S2 = 0xac2a;
constexpr uint16_t kCmMvsa01SameRegReserved = 0xac22;
constexpr uint16_t kCmMva01sS1S3 = 0xacee;

// Zcmt encodings.
constexpr uint16_t kCmJtIdx5 = 0xa016;
constexpr uint16_t kCmJaltIdx35 = 0xa08e;

// Minimal RV64 Zce encoding adapter exercising AddRiscVZc*Getters end-to-end.
class RiscVZce64TestEncoding : public RiscVZce64EncodingBase,
                               public RiscVEncodingCommon {
 public:
  explicit RiscVZce64TestEncoding(RiscVState* state) : state_(state) {
    source_op_getters_.insert({*SourceOpEnum::kNone, []() { return nullptr; }});
    dest_op_getters_.insert(
        {*DestOpEnum::kNone, [](int /*latency*/) { return nullptr; }});
    list_source_op_getters_.insert(
        {*ListSourceOpEnum::kNone,
         []() { return std::vector<SourceOperandInterface*>{}; }});
    list_dest_op_getters_.insert(
        {*ListDestOpEnum::kNone, [](const std::vector<int>& /*latency*/) {
           return std::vector<DestinationOperandInterface*>{};
         }});

    AddRiscVZca64SourceGetters<SourceOpEnum, Extractors, RV64Register,
                               RVFpRegister>(source_op_getters_, this);
    AddRiscVZcaDestGetters<DestOpEnum, Extractors, RV64Register, RVFpRegister>(
        dest_op_getters_, this);
    AddRiscVZcbSourceGetters<SourceOpEnum, Extractors, RV64Register,
                             RVFpRegister>(source_op_getters_, this);
    AddRiscVZcbDestGetters<DestOpEnum, Extractors, RV64Register, RVFpRegister>(
        dest_op_getters_, this);
    AddRiscVZcmpSourceGetters<SourceOpEnum, Extractors, RV64Register,
                              RVFpRegister>(source_op_getters_, this);
    AddRiscVZcmpDestGetters<DestOpEnum, Extractors, RV64Register, RVFpRegister>(
        dest_op_getters_, this);
    AddRiscVZcmpListSourceGetters<ListSourceOpEnum, Extractors, RV64Register,
                                  RVFpRegister>(list_source_op_getters_, this);
    AddRiscVZcmpListDestGetters<ListDestOpEnum, Extractors, RV64Register,
                                RVFpRegister>(list_dest_op_getters_, this);
    AddRiscVZcmtSourceGetters<SourceOpEnum, Extractors, RV64Register,
                              RVFpRegister>(source_op_getters_, this);
  }

  void ParseInstruction(uint16_t inst_word) {
    inst_word_ = inst_word;
    opcode_ = DecodeRiscVZce64Inst16(inst_word);
  }

  OpcodeEnum GetOpcode(SlotEnum /*slot*/, int /*entry*/) override {
    return opcode_;
  }

  PredicateOperandInterface* GetPredicate(SlotEnum /*slot*/, int /*entry*/,
                                          OpcodeEnum /*opcode*/,
                                          PredOpEnum /*op*/) override {
    return nullptr;
  }

  SourceOperandInterface* GetSource(SlotEnum /*slot*/, int /*entry*/,
                                    OpcodeEnum /*opcode*/, SourceOpEnum op,
                                    int /*source_no*/) override {
    auto it = source_op_getters_.find(*op);
    if (it == source_op_getters_.end()) {
      LOG(ERROR) << "Missing source op getter for enum " << *op;
      return nullptr;
    }
    return it->second();
  }

  std::vector<SourceOperandInterface*> GetSources(SlotEnum /*slot*/,
                                                  int /*entry*/,
                                                  OpcodeEnum /*opcode*/,
                                                  ListSourceOpEnum op,
                                                  int /*source_no*/) override {
    auto it = list_source_op_getters_.find(*op);
    if (it == list_source_op_getters_.end()) {
      LOG(ERROR) << "Missing list source op getter for enum " << *op;
      return {};
    }
    return it->second();
  }

  DestinationOperandInterface* GetDestination(SlotEnum /*slot*/, int /*entry*/,
                                              OpcodeEnum /*opcode*/,
                                              DestOpEnum op, int /*dest_no*/,
                                              int latency) override {
    auto it = dest_op_getters_.find(*op);
    if (it == dest_op_getters_.end()) {
      LOG(ERROR) << "Missing dest op getter for enum " << *op;
      return nullptr;
    }
    return it->second(latency);
  }

  std::vector<DestinationOperandInterface*> GetDestinations(
      SlotEnum /*slot*/, int /*entry*/, OpcodeEnum /*opcode*/,
      ListDestOpEnum op, int /*dest_no*/,
      const std::vector<int>& latency) override {
    auto it = list_dest_op_getters_.find(*op);
    if (it == list_dest_op_getters_.end()) {
      LOG(ERROR) << "Missing list dest op getter for enum " << *op;
      return {};
    }
    return it->second(latency);
  }

  int GetLatency(SlotEnum /*slot*/, int /*entry*/, OpcodeEnum /*opcode*/,
                 DestOpEnum /*op*/, int /*dest_no*/) override {
    return 0;
  }

  ResourceOperandInterface* GetSimpleResourceOperand(
      SlotEnum /*slot*/, int /*entry*/, OpcodeEnum /*opcode*/,
      SimpleResourceVector& /*resource_vec*/, int /*end*/) override {
    return nullptr;
  }

  ResourceOperandInterface* GetComplexResourceOperand(
      SlotEnum /*slot*/, int /*entry*/, OpcodeEnum /*opcode*/,
      ComplexResourceEnum /*resource*/, int /*begin*/, int /*end*/) override {
    return nullptr;
  }

  RiscVState* state() const override { return state_; }
  SimpleResourcePool* resource_pool() override { return nullptr; }
  uint32_t inst_word() const override { return inst_word_; }

  const SourceOpGetterMap& source_op_getters() const {
    return source_op_getters_;
  }
  const DestOpGetterMap& dest_op_getters() const { return dest_op_getters_; }
  const ListSourceOpGetterMap& list_source_op_getters() const {
    return list_source_op_getters_;
  }
  const ListDestOpGetterMap& list_dest_op_getters() const {
    return list_dest_op_getters_;
  }

 private:
  RiscVState* state_;
  uint32_t inst_word_ = 0;
  OpcodeEnum opcode_ = OpcodeEnum::kNone;
  SourceOpGetterMap source_op_getters_;
  DestOpGetterMap dest_op_getters_;
  ListSourceOpGetterMap list_source_op_getters_;
  ListDestOpGetterMap list_dest_op_getters_;
};

class RiscVZce64TestIsaFactory : public RiscVZce64InstructionSetFactory {
 public:
  std::unique_ptr<RiscvZce64Slot> CreateRiscvZce64Slot(
      ::mpact::sim::generic::ArchState* state) override {
    return std::make_unique<RiscvZce64Slot>(state);
  }
};

struct InstructionDeleter {
  void operator()(Instruction* inst) const {
    if (inst != nullptr) inst->DecRef();
  }
};
using InstructionPtr = std::unique_ptr<Instruction, InstructionDeleter>;

class RiscVZce64EncodingTest : public testing::Test {
 protected:
  RiscVZce64EncodingTest()
      : state_("rv64_zce_test", RiscVXlen::RV64, &memory_),
        encoding_(&state_),
        isa_(&state_, &isa_factory_) {}

  InstructionPtr Decode16(uint64_t address, uint16_t word) {
    encoding_.ParseInstruction(word);
    return InstructionPtr(isa_.Decode(address, &encoding_));
  }

  void SetReg(absl::string_view name, uint64_t value) {
    RV64Register* reg = state_.GetRegister<RV64Register>(name).first;
    reg->data_buffer()->Set<uint64_t>(0, value);
  }

  uint64_t GetReg(absl::string_view name) {
    RV64Register* reg = state_.GetRegister<RV64Register>(name).first;
    return reg->data_buffer()->Get<uint64_t>(0);
  }

  template <typename T>
  void WriteMem(uint64_t address, T value) {
    DataBuffer* db = state_.db_factory()->Allocate<T>(1);
    db->Set<T>(0, value);
    memory_.Store(address, db);
    db->DecRef();
  }

  template <typename T>
  T ReadMem(uint64_t address) {
    DataBuffer* db = state_.db_factory()->Allocate<T>(1);
    memory_.Load(address, db, nullptr, nullptr);
    const T value = db->Get<T>(0);
    db->DecRef();
    return value;
  }

  FlatDemandMemory memory_;
  RiscVState state_;
  RiscVZce64TestEncoding encoding_;
  RiscVZce64TestIsaFactory isa_factory_;
  RiscVZce64InstructionSet isa_;
};

class StubEncodingCommon : public RiscVEncodingCommon {
 public:
  explicit StubEncodingCommon(RiscVState* state) : state_(state) {}

  void set_inst_word(uint32_t inst_word) { inst_word_ = inst_word; }

  RiscVState* state() const override { return state_; }
  SimpleResourcePool* resource_pool() override { return nullptr; }
  uint32_t inst_word() const override { return inst_word_; }

 private:
  RiscVState* state_;
  uint32_t inst_word_ = 0;
};

enum class StubSourceOpEnum {
  kC3rs1,
  kC3rs2,
  kRd,
  kCrs1,
  kCrs2,
  kICbImm8,
  kICiImm6,
  kICiImm612,
  kICiImm6x16,
  kICiUimm6,
  kICiUimm6x4,
  kICiUimm6x8,
  kICiwUimm8x4,
  kICjImm11,
  kIClUimm5x4,
  kIClUimm5x8,
  kICssUimm6x4,
  kICssUimm6x8,
  kX0,
  kX2,
  kC3frs2,
  kCfrs2,
  kC3drs2,
  kCdrs2,
};

enum class StubDestOpEnum {
  kC3rd,
  kC3rs1,
  kNextPc,
  kRd,
  kX0,
  kX1,
  kX2,
  kC3frd,
  kC3drd,
};

TEST_F(RiscVZce64EncodingTest, AllGettersRegistered) {
  for (int i = *SourceOpEnum::kNone; i < *SourceOpEnum::kPastMaxValue; ++i) {
    EXPECT_TRUE(encoding_.source_op_getters().contains(i))
        << "Missing source getter for enum " << i;
  }
  for (int i = *DestOpEnum::kNone; i < *DestOpEnum::kPastMaxValue; ++i) {
    EXPECT_TRUE(encoding_.dest_op_getters().contains(i))
        << "Missing dest getter for enum " << i;
  }
  for (int i = *ListSourceOpEnum::kNone; i < *ListSourceOpEnum::kPastMaxValue;
       ++i) {
    EXPECT_TRUE(encoding_.list_source_op_getters().contains(i))
        << "Missing list source getter for enum " << i;
  }
  for (int i = *ListDestOpEnum::kNone; i < *ListDestOpEnum::kPastMaxValue;
       ++i) {
    EXPECT_TRUE(encoding_.list_dest_op_getters().contains(i))
        << "Missing list dest getter for enum " << i;
  }
}

TEST_F(RiscVZce64EncodingTest, ZeroGetterKeyOverwritesAcrossExtensions) {
  SourceOpGetterMap zca_src;
  SourceOpGetterMap zcb_src;
  SourceOpGetterMap zcmp_src;
  SourceOpGetterMap zcmt_src;
  AddRiscVZca64SourceGetters<SourceOpEnum, Extractors, RV64Register,
                             RVFpRegister>(zca_src, &encoding_);
  AddRiscVZcbSourceGetters<SourceOpEnum, Extractors, RV64Register,
                           RVFpRegister>(zcb_src, &encoding_);
  AddRiscVZcmpSourceGetters<SourceOpEnum, Extractors, RV64Register,
                            RVFpRegister>(zcmp_src, &encoding_);
  AddRiscVZcmtSourceGetters<SourceOpEnum, Extractors, RV64Register,
                            RVFpRegister>(zcmt_src, &encoding_);

  // Sum equality with the combined map (which also includes `kNone`) proves
  // zero key overwrites across all extensions.
  EXPECT_EQ(zca_src.size(), 20);
  EXPECT_EQ(zcb_src.size(), 2);
  EXPECT_EQ(zcmp_src.size(), 6);
  EXPECT_EQ(zcmt_src.size(), 1);
  EXPECT_EQ(
      encoding_.source_op_getters().size(),
      zca_src.size() + zcb_src.size() + zcmp_src.size() + zcmt_src.size() + 1);

  DestOpGetterMap zca_dst;
  DestOpGetterMap zcb_dst;
  DestOpGetterMap zcmp_dst;
  AddRiscVZcaDestGetters<DestOpEnum, Extractors, RV64Register, RVFpRegister>(
      zca_dst, &encoding_);
  AddRiscVZcbDestGetters<DestOpEnum, Extractors, RV64Register, RVFpRegister>(
      zcb_dst, &encoding_);
  AddRiscVZcmpDestGetters<DestOpEnum, Extractors, RV64Register, RVFpRegister>(
      zcmp_dst, &encoding_);

  EXPECT_EQ(zca_dst.size(), 7);
  EXPECT_TRUE(zcb_dst.empty());
  EXPECT_EQ(zcmp_dst.size(), 4);
  EXPECT_EQ(encoding_.dest_op_getters().size(),
            zca_dst.size() + zcb_dst.size() + zcmp_dst.size() + 1);
}

TEST(RiscVZce64GettersTest, ZcfZcdGettersPreserveZcaAndBindFpRegisters) {
  FlatDemandMemory stub_memory;
  RiscVState stub_state("rv32_zcf_zcd_stub", RiscVXlen::RV32, &stub_memory);
  StubEncodingCommon stub_common(&stub_state);

  SourceOpGetterMap src_getters;
  SourceOpGetterMap zcf_src;
  SourceOpGetterMap zcd_src;
  AddRiscVZcaSourceGetters<StubSourceOpEnum, Extractors, RV32Register,
                           RVFpRegister>(src_getters, &stub_common);
  EXPECT_EQ(src_getters.size(), 17);
  AddRiscVZcDoublewordImmSourceGetters<StubSourceOpEnum, Extractors,
                                       RV32Register, RVFpRegister>(
      src_getters, &stub_common);
  EXPECT_EQ(src_getters.size(), 20);
  AddRiscVZcfSourceGetters<StubSourceOpEnum, Extractors, RV32Register,
                           RVFpRegister>(zcf_src, &stub_common);
  AddRiscVZcdSourceGetters<StubSourceOpEnum, Extractors, RV32Register,
                           RVFpRegister>(zcd_src, &stub_common);
  EXPECT_EQ(zcf_src.size(), 2);
  EXPECT_EQ(zcd_src.size(), 2);
  AddRiscVZcfSourceGetters<StubSourceOpEnum, Extractors, RV32Register,
                           RVFpRegister>(src_getters, &stub_common);
  AddRiscVZcdSourceGetters<StubSourceOpEnum, Extractors, RV32Register,
                           RVFpRegister>(src_getters, &stub_common);
  EXPECT_EQ(src_getters.size(), 20 + zcf_src.size() + zcd_src.size());

  // Also verify RV64 Zca64 + Zcd composes with zero overwrites.
  SourceOpGetterMap rv64_src;
  AddRiscVZca64SourceGetters<StubSourceOpEnum, Extractors, RV64Register,
                             RVFpRegister>(rv64_src, &stub_common);
  EXPECT_EQ(rv64_src.size(), 20);
  AddRiscVZcdSourceGetters<StubSourceOpEnum, Extractors, RV64Register,
                           RVFpRegister>(rv64_src, &stub_common);
  EXPECT_EQ(rv64_src.size(), 20 + zcd_src.size());

  DestOpGetterMap dst_getters;
  DestOpGetterMap zcf_dst;
  DestOpGetterMap zcd_dst;
  AddRiscVZcaDestGetters<StubDestOpEnum, Extractors, RV32Register,
                         RVFpRegister>(dst_getters, &stub_common);
  EXPECT_EQ(dst_getters.size(), 7);
  AddRiscVZcfDestGetters<StubDestOpEnum, Extractors, RV32Register,
                         RVFpRegister>(zcf_dst, &stub_common);
  AddRiscVZcdDestGetters<StubDestOpEnum, Extractors, RV32Register,
                         RVFpRegister>(zcd_dst, &stub_common);
  EXPECT_EQ(zcf_dst.size(), 1);
  EXPECT_EQ(zcd_dst.size(), 1);
  AddRiscVZcfDestGetters<StubDestOpEnum, Extractors, RV32Register,
                         RVFpRegister>(dst_getters, &stub_common);
  AddRiscVZcdDestGetters<StubDestOpEnum, Extractors, RV32Register,
                         RVFpRegister>(dst_getters, &stub_common);
  EXPECT_EQ(dst_getters.size(), 7 + zcf_dst.size() + zcd_dst.size());

  auto eval_u32 = [&](StubSourceOpEnum key) -> uint32_t {
    std::unique_ptr<SourceOperandInterface> op(src_getters.at(*key)());
    EXPECT_NE(op, nullptr);
    return op != nullptr ? op->AsUint32(0) : 0;
  };
  auto eval_str = [&](StubSourceOpEnum key) -> std::string {
    std::unique_ptr<SourceOperandInterface> op(src_getters.at(*key)());
    EXPECT_NE(op, nullptr);
    return op != nullptr ? op->AsString() : "";
  };

  // CI/CL/CSS: verify Zcd does not overwrite Zca *ImmD getters with *ImmW.
  stub_common.set_inst_word(0x6512);  // CI: ImmD == 256, ImmW == 4.
  EXPECT_EQ(eval_u32(StubSourceOpEnum::kICiUimm6x8), 256);
  EXPECT_EQ(eval_u32(StubSourceOpEnum::kICiUimm6x4), 4);

  stub_common.set_inst_word(0x6044);  // CL/CS: ImmD == 128, ImmW == 4, f9/fs1.
  EXPECT_EQ(eval_u32(StubSourceOpEnum::kIClUimm5x8), 128);
  EXPECT_EQ(eval_u32(StubSourceOpEnum::kIClUimm5x4), 4);
  EXPECT_EQ(eval_str(StubSourceOpEnum::kC3frs2), "fs1");
  EXPECT_EQ(eval_str(StubSourceOpEnum::kC3drs2), "fs1");

  stub_common.set_inst_word(0xe20a);  // CSS: ImmD == 256, ImmW == 4, f2/ft2.
  EXPECT_EQ(eval_u32(StubSourceOpEnum::kICssUimm6x8), 256);
  EXPECT_EQ(eval_u32(StubSourceOpEnum::kICssUimm6x4), 4);
  EXPECT_EQ(eval_str(StubSourceOpEnum::kCfrs2), "ft2");
  EXPECT_EQ(eval_str(StubSourceOpEnum::kCdrs2), "ft2");

  // Verify kC3frd and kC3drd bind 64-bit RVFpRegister with ABI aliases.
  stub_common.set_inst_word(0x6044);
  RV32Register* x9 = stub_state.GetRegister<RV32Register>("x9").first;
  RVFpRegister* f9 = stub_state.GetRegister<RVFpRegister>("f9").first;
  x9->data_buffer()->Set<uint32_t>(0, 0xdeadbeefU);
  f9->data_buffer()->Set<uint64_t>(0, 0);

  constexpr std::array<std::pair<StubDestOpEnum, uint64_t>, 2> kFpDestCases = {{
      {StubDestOpEnum::kC3frd, 0x1111'2222'3333'4444ULL},
      {StubDestOpEnum::kC3drd, 0x5555'6666'7777'8888ULL},
  }};
  for (const auto& [key, value] : kFpDestCases) {
    std::unique_ptr<DestinationOperandInterface> op(dst_getters.at(*key)(0));
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->AsString(), "fs1");
    DataBuffer* db = op->AllocateDataBuffer();
    EXPECT_EQ(db->size<uint64_t>(), 1);
    db->SetSubmit<uint64_t>(0, value);
    EXPECT_EQ(f9->data_buffer()->Get<uint64_t>(0), value);
  }
  EXPECT_EQ(x9->data_buffer()->Get<uint32_t>(0), 0xdeadbeefU);
}

TEST_F(RiscVZce64EncodingTest, DecodeBinaryZca64AndReserved) {
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCnop), OpcodeEnum::kCnop);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCsrliX8Shamt32), OpcodeEnum::kCsrli);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCsraiX9Shamt63), OpcodeEnum::kCsrai);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCslliX10Shamt33), OpcodeEnum::kCslli);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCaddiwX10Neg1), OpcodeEnum::kCaddiw);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCaddiwX10Zero), OpcodeEnum::kCaddiw);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCldX9Off8X8), OpcodeEnum::kCld);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCsdX9Off16X8), OpcodeEnum::kCsd);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCldspX10Off8), OpcodeEnum::kCldsp);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCsdspX0Off16), OpcodeEnum::kCsdsp);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCaddwX8X9), OpcodeEnum::kCaddw);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCsubwX8X9), OpcodeEnum::kCsubw);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCmvX10X11), OpcodeEnum::kCmv);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCaddX10X11), OpcodeEnum::kCadd);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCjPlus4), OpcodeEnum::kCj);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCjalrX10), OpcodeEnum::kCjalr);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCluiX10Imm1), OpcodeEnum::kClui);

  // Reserved encodings and Zcd encodings must decode to kNone.
  EXPECT_EQ(DecodeRiscVZce64Inst16(0x0000), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCaddiwX0Reserved), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCluiX0Zero), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCaddi16spZero), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCluiZero), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCjrX0Reserved), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCldspRdZero), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCfldExcluded), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCfsdExcluded), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCfldspExcluded), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCfsdspUnallocExcluded), OpcodeEnum::kNone);
  // 0xa002 overlaps c.fsdsp in Zcd, but decodes to cm.jt 0 under Zce.
  EXPECT_EQ(DecodeRiscVZce64Inst16(0xa002), OpcodeEnum::kCmJt);
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZca64HintsAsNop) {
  struct HintCase {
    uint16_t word;
    OpcodeEnum opcode;
  };
  constexpr std::array<HintCase, 13> kHints = {{
      {kCslliShamtZero, OpcodeEnum::kCslliShamt0Hint},
      {kCslliX0ShamtZero, OpcodeEnum::kCslliShamt0Hint},
      {kCsrliShamtZero, OpcodeEnum::kCsrliHint},
      {kCsraiShamtZero, OpcodeEnum::kCsraiHint},
      {kCslliX0Shamt1, OpcodeEnum::kCslliHint},
      {0x1002, OpcodeEnum::kCslliHint},
      {kCnopHint, OpcodeEnum::kCnopHint},
      {kCaddiHint, OpcodeEnum::kCaddiHint},
      {kCliHint, OpcodeEnum::kCliHint},
      {kCluiHint, OpcodeEnum::kCluiHint},
      {kCmvHint, OpcodeEnum::kCmvHint},
      {kCaddHint, OpcodeEnum::kCaddHint},
      {kCaddNtlHint, OpcodeEnum::kCaddNtlHint},
  }};
  bool trapped = false;
  state_.set_on_trap(
      [&](bool, uint64_t, uint64_t, uint64_t, const Instruction*) {
        trapped = true;
        return true;
      });
  SetReg("x1", 0x1111);
  SetReg("x2", 0x2222);
  SetReg("x8", 0x8888);
  for (const HintCase& tc : kHints) {
    SCOPED_TRACE(tc.word);
    EXPECT_EQ(DecodeRiscVZce64Inst16(tc.word), tc.opcode);
    InstructionPtr inst = Decode16(0x1000, tc.word);
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->opcode(), static_cast<uint32_t>(tc.opcode));
    inst->Execute(nullptr);
    EXPECT_FALSE(trapped);
    EXPECT_EQ(GetReg("x1"), 0x1111);
    EXPECT_EQ(GetReg("x2"), 0x2222);
    EXPECT_EQ(GetReg("x8"), 0x8888);
  }
}

TEST_F(RiscVZce64EncodingTest, DecodeBinaryZcbZcmpZcmt) {
  EXPECT_EQ(DecodeRiscVZce64Inst16(kClbuX9Off1X8), OpcodeEnum::kCLbu);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kClbuX9Off2X8), OpcodeEnum::kCLbu);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCsbX9Off1X8), OpcodeEnum::kCSb);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCsbX9Off2X8), OpcodeEnum::kCSb);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kClhuX9Off2X8), OpcodeEnum::kCLhu);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kClhX9Off0X8), OpcodeEnum::kCLh);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCshX9Off2X8), OpcodeEnum::kCSh);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCzextbX9), OpcodeEnum::kCZextB);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCsextbX9), OpcodeEnum::kCSextB);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCzexthX9), OpcodeEnum::kCZextH);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCsexthX9), OpcodeEnum::kCSextH);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCzextwX9), OpcodeEnum::kCZextW);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCnotX9), OpcodeEnum::kCNot);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCmulX9X10), OpcodeEnum::kCMul);

  EXPECT_EQ(DecodeRiscVZce64Inst16(kCmPushRlist6Spimm1), OpcodeEnum::kCmPush);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCmPushRlist15Spimm3), OpcodeEnum::kCmPush);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCmPushRlist3Reserved), OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCmPopRlist5Spimm1), OpcodeEnum::kCmPop);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCmPopretRlist4Spimm0),
            OpcodeEnum::kCmPopret);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCmPopretzRlist15Spimm3),
            OpcodeEnum::kCmPopretz);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCmMvsa01S0S2), OpcodeEnum::kCmMvsa01);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCmMvsa01SameRegReserved),
            OpcodeEnum::kNone);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCmMva01sS1S3), OpcodeEnum::kCmMva01s);

  EXPECT_EQ(DecodeRiscVZce64Inst16(kCmJtIdx5), OpcodeEnum::kCmJt);
  EXPECT_EQ(DecodeRiscVZce64Inst16(kCmJaltIdx35), OpcodeEnum::kCmJalt);
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZca64ShiftShamt32AndAlias) {
  SetReg("x8", 0x1234'5678'0000'0000ULL);
  InstructionPtr srli = Decode16(0x1000, kCsrliX8Shamt32);
  ASSERT_NE(srli, nullptr);
  EXPECT_EQ(srli->Source(0)->AsString(), "s0");
  EXPECT_EQ(srli->Source(1)->AsUint32(0), 32);
  EXPECT_EQ(srli->Destination(0)->AsString(), "s0");
  srli->Execute(nullptr);
  EXPECT_EQ(GetReg("x8"), 0x1234'5678ULL);
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZca64AddiwSignExtend) {
  SetReg("x10", 0x1'0000'0000ULL);
  InstructionPtr addiw = Decode16(0x1002, kCaddiwX10Neg1);
  ASSERT_NE(addiw, nullptr);
  EXPECT_EQ(addiw->Source(0)->AsString(), "a0");
  EXPECT_EQ(addiw->Destination(0)->AsString(), "a0");
  addiw->Execute(nullptr);
  EXPECT_EQ(GetReg("x10"), 0xffff'ffff'ffff'ffffULL);
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZca64CjDiscardsLinkToX0Dest) {
  SetReg("x0", 0);
  InstructionPtr cj = Decode16(0x1004, kCjPlus4);
  ASSERT_NE(cj, nullptr);
  EXPECT_EQ(cj->Destination(1)->AsString(), "zero");
  cj->Execute(nullptr);
  state_.AdvanceDelayLines();
  EXPECT_EQ(GetReg(RiscVState::kPcName), 0x1008);
  EXPECT_EQ(GetReg("x0"), 0);
  EXPECT_EQ(GetReg("X0Dest"), 0x1006);
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZca64CsdspZeroAndNonZeroSource) {
  SetReg("x2", 0x3000);
  WriteMem<uint64_t>(0x3010, 0x1111'2222'3333'4444ULL);
  InstructionPtr csdsp_zero = Decode16(0x1006, kCsdspX0Off16);
  ASSERT_NE(csdsp_zero, nullptr);
  EXPECT_EQ(csdsp_zero->Source(0)->AsString(), "sp");
  EXPECT_EQ(csdsp_zero->Source(1)->AsUint32(0), 16);
  EXPECT_EQ(csdsp_zero->Source(2)->AsUint64(0), 0);
  csdsp_zero->Execute(nullptr);
  EXPECT_EQ(ReadMem<uint64_t>(0x3010), 0);

  // Also exercise the non-zero kCrs2 branch.
  SetReg("x11", 0xdead'beef'cafe'babeULL);
  InstructionPtr csdsp_nonzero = Decode16(0x1008, kCsdspX11Off16);
  ASSERT_NE(csdsp_nonzero, nullptr);
  EXPECT_EQ(csdsp_nonzero->Source(2)->AsString(), "a1");
  csdsp_nonzero->Execute(nullptr);
  EXPECT_EQ(ReadMem<uint64_t>(0x3010), 0xdead'beef'cafe'babeULL);
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZca64CluiShiftedImmediate) {
  InstructionPtr clui = Decode16(0x1008, kCluiX10Imm1);
  ASSERT_NE(clui, nullptr);
  EXPECT_EQ(clui->Source(0)->AsInt32(0), 0x1000);
  EXPECT_EQ(clui->Destination(0)->AsString(), "a0");
  clui->Execute(nullptr);
  EXPECT_EQ(GetReg("x10"), 0x1000);
}

TEST_F(RiscVZce64EncodingTest,
       DecodeAndExecuteZca64DoublewordLoadOffsetsAndAliases) {
  SetReg("x2", 0x3000);
  WriteMem<uint64_t>(0x3008, 0x0123'4567'89ab'cdefULL);
  InstructionPtr cldsp = Decode16(0x100a, kCldspX10Off8);
  ASSERT_NE(cldsp, nullptr);
  EXPECT_EQ(cldsp->Source(1)->AsUint32(0), 8);
  ASSERT_NE(cldsp->child(), nullptr);
  EXPECT_EQ(cldsp->child()->Destination(0)->AsString(), "a0");
  cldsp->Execute(nullptr);
  EXPECT_EQ(GetReg("x10"), 0x0123'4567'89ab'cdefULL);

  SetReg("x8", 0x4000);
  WriteMem<uint64_t>(0x4008, 0xfedc'ba98'7654'3210ULL);
  InstructionPtr cld = Decode16(0x100c, kCldX9Off8X8);
  ASSERT_NE(cld, nullptr);
  EXPECT_EQ(cld->Source(1)->AsUint32(0), 8);
  ASSERT_NE(cld->child(), nullptr);
  EXPECT_EQ(cld->child()->Destination(0)->AsString(), "s1");
  cld->Execute(nullptr);
  EXPECT_EQ(GetReg("x9"), 0xfedc'ba98'7654'3210ULL);
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZca64WordAndDoublewordMemOps) {
  SetReg("x2", 0x3000);
  SetReg("x8", 0x3000);

  // Word loads (sign-extended) via x2 (clwsp) and c3rs1 (clw).
  WriteMem<uint32_t>(0x3008, 0x8000'1234U);
  WriteMem<uint32_t>(0x300c, 0x8000'0005U);
  InstructionPtr clwsp = Decode16(0x1000, kClwspX10Off8);
  ASSERT_NE(clwsp, nullptr);
  EXPECT_EQ(clwsp->opcode(), static_cast<uint32_t>(OpcodeEnum::kClwsp));
  EXPECT_EQ(clwsp->Source(1)->AsUint32(0), 8);
  clwsp->Execute(nullptr);
  EXPECT_EQ(GetReg("x10"), 0xffff'ffff'8000'1234ULL);

  InstructionPtr clw = Decode16(0x1002, kClwX9Off12X8);
  ASSERT_NE(clw, nullptr);
  EXPECT_EQ(clw->opcode(), static_cast<uint32_t>(OpcodeEnum::kClw));
  EXPECT_EQ(clw->Source(1)->AsUint32(0), 12);
  clw->Execute(nullptr);
  EXPECT_EQ(GetReg("x9"), 0xffff'ffff'8000'0005ULL);

  // Word/doubleword stores via x2 (cswsp) and c3rs1 (csw, csd).
  SetReg("x11", 0xdead'beef'1122'3344ULL);
  InstructionPtr cswsp = Decode16(0x1004, kCswspX11Off4);
  ASSERT_NE(cswsp, nullptr);
  EXPECT_EQ(cswsp->opcode(), static_cast<uint32_t>(OpcodeEnum::kCswsp));
  EXPECT_EQ(cswsp->Source(1)->AsUint32(0), 4);
  cswsp->Execute(nullptr);
  EXPECT_EQ(ReadMem<uint32_t>(0x3004), 0x1122'3344U);

  SetReg("x9", 0x1234'5678'5566'7788ULL);
  InstructionPtr csw = Decode16(0x1006, kCswX9Off12X8);
  ASSERT_NE(csw, nullptr);
  EXPECT_EQ(csw->opcode(), static_cast<uint32_t>(OpcodeEnum::kCsw));
  EXPECT_EQ(csw->Source(1)->AsUint32(0), 12);
  csw->Execute(nullptr);
  EXPECT_EQ(ReadMem<uint32_t>(0x300c), 0x5566'7788U);

  InstructionPtr csd = Decode16(0x1008, kCsdX9Off16X8);
  ASSERT_NE(csd, nullptr);
  EXPECT_EQ(csd->opcode(), static_cast<uint32_t>(OpcodeEnum::kCsd));
  EXPECT_EQ(csd->Source(1)->AsUint32(0), 16);
  csd->Execute(nullptr);
  EXPECT_EQ(ReadMem<uint64_t>(0x3010), 0x1234'5678'5566'7788ULL);
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZca64AluOps) {
  struct UnaryCase {
    absl::string_view name;
    uint16_t word;
    OpcodeEnum opcode;
    absl::string_view src_reg;
    uint64_t init_val;
    absl::string_view dst_reg;
    uint64_t expected;
  };
  constexpr std::array<UnaryCase, 7> kUnaryCases = {{
      {"cli", kCliX10Neg1, OpcodeEnum::kCli, "x10", 0x1234, "x10",
       0xffff'ffff'ffff'ffffULL},
      {"caddi", kCaddiX10Plus5, OpcodeEnum::kCaddi, "x10", 10, "x10", 15},
      {"caddi16sp", kCaddi16spPlus16, OpcodeEnum::kCaddi16sp, "x2", 0x4000,
       "x2", 0x4010},
      {"caddi4spn", kCaddi4spnX8Plus4, OpcodeEnum::kCaddi4spn, "x2", 0x4000,
       "x8", 0x4004},
      {"cslli", kCslliX10Shamt33, OpcodeEnum::kCslli, "x10", 3, "x10",
       0x6'0000'0000ULL},
      {"csrai", kCsraiX9Shamt63, OpcodeEnum::kCsrai, "x9",
       0x8000'0000'0000'0000ULL, "x9", 0xffff'ffff'ffff'ffffULL},
      {"candi", kCandiX8Mask15, OpcodeEnum::kCandi, "x8", 0x1234'56abULL, "x8",
       0x0bULL},
  }};
  for (const UnaryCase& tc : kUnaryCases) {
    SCOPED_TRACE(tc.name);
    SetReg(tc.src_reg, tc.init_val);
    InstructionPtr inst = Decode16(0x1000, tc.word);
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->opcode(), static_cast<uint32_t>(tc.opcode));
    inst->Execute(nullptr);
    EXPECT_EQ(GetReg(tc.dst_reg), tc.expected);
  }

  struct BinaryCase {
    absl::string_view name;
    uint16_t word;
    OpcodeEnum opcode;
    absl::string_view dst_reg;
    uint64_t dst_init;
    absl::string_view src2_reg;
    uint64_t src2_val;
    uint64_t expected;
  };
  constexpr std::array<BinaryCase, 8> kBinaryCases = {{
      // Non-zero dst_init distinguishes c.mv from c.add.
      {"cmv", kCmvX10X11, OpcodeEnum::kCmv, "x10", 0x1234'5678'9abc'def0ULL,
       "x11", 0xfeed'face'1234'5678ULL, 0xfeed'face'1234'5678ULL},
      {"cadd", kCaddX10X11, OpcodeEnum::kCadd, "x10", 100, "x11", 234, 334},
      {"cand", kCandX8X9, OpcodeEnum::kCand, "x8", 0xff00'ff00ULL, "x9",
       0x0ff0'0ff0ULL, 0x0f00'0f00ULL},
      {"cor", kCorX8X9, OpcodeEnum::kCor, "x8", 0xf000ULL, "x9", 0x0f05ULL,
       0xff05ULL},
      {"cxor", kCxorX8X9, OpcodeEnum::kCxor, "x8", 0xff00ULL, "x9", 0x0ff0ULL,
       0xf0f0ULL},
      {"csub", kCsubX8X9, OpcodeEnum::kCsub, "x8", 500, "x9", 123, 377},
      {"caddw", kCaddwX8X9, OpcodeEnum::kCaddw, "x8", 0x7fff'ffffULL, "x9", 1,
       0xffff'ffff'8000'0000ULL},
      {"csubw", kCsubwX8X9, OpcodeEnum::kCsubw, "x8", 0x1'0000'0001ULL, "x9", 2,
       0xffff'ffff'ffff'ffffULL},
  }};
  for (const BinaryCase& tc : kBinaryCases) {
    SCOPED_TRACE(tc.name);
    SetReg(tc.dst_reg, tc.dst_init);
    SetReg(tc.src2_reg, tc.src2_val);
    InstructionPtr inst = Decode16(0x1000, tc.word);
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->opcode(), static_cast<uint32_t>(tc.opcode));
    inst->Execute(nullptr);
    EXPECT_EQ(GetReg(tc.dst_reg), tc.expected);
  }
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZca64ControlFlowAndSystem) {
  // Conditional branches (taken and not taken).
  struct BranchCase {
    absl::string_view name;
    uint16_t word;
    OpcodeEnum opcode;
    absl::string_view reg;
    uint64_t val;
    bool taken;
    uint64_t expected_pc;
  };
  constexpr std::array<BranchCase, 4> kBranches = {{
      {"cbeqz_taken", kCbeqzX8Plus4, OpcodeEnum::kCbeqz, "x8", 0, true, 0x1004},
      {"cbeqz_nt", kCbeqzX8Plus4, OpcodeEnum::kCbeqz, "x8", 1, false, 0x1000},
      {"cbnez_taken", kCbnezX9Plus4, OpcodeEnum::kCbnez, "x9", 42, true,
       0x1004},
      {"cbnez_nt", kCbnezX9Plus4, OpcodeEnum::kCbnez, "x9", 0, false, 0x1000},
  }};
  for (const BranchCase& tc : kBranches) {
    SCOPED_TRACE(tc.name);
    state_.set_branch(false);
    SetReg(RiscVState::kPcName, 0x1000);
    SetReg(tc.reg, tc.val);
    InstructionPtr inst = Decode16(0x1000, tc.word);
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->opcode(), static_cast<uint32_t>(tc.opcode));
    EXPECT_EQ(inst->Source(2)->AsInt32(0), 4);
    inst->Execute(nullptr);
    state_.AdvanceDelayLines();
    EXPECT_EQ(state_.branch(), tc.taken);
    EXPECT_EQ(GetReg(RiscVState::kPcName), tc.expected_pc);
  }

  // Indirect jumps (c.jr and c.jalr) clear target LSB.
  SetReg("x0", 0);
  SetReg("x10", 0x2003);
  InstructionPtr cjr = Decode16(0x1000, kCjrX10);
  ASSERT_NE(cjr, nullptr);
  EXPECT_EQ(cjr->opcode(), static_cast<uint32_t>(OpcodeEnum::kCjr));
  EXPECT_EQ(cjr->Source(0)->AsString(), "a0");
  cjr->Execute(nullptr);
  state_.AdvanceDelayLines();
  EXPECT_EQ(GetReg(RiscVState::kPcName), 0x2002);
  EXPECT_EQ(GetReg("x0"), 0);
  EXPECT_EQ(GetReg("X0Dest"), 0x1002);

  SetReg("x1", 0);
  SetReg("x10", 0x2005);
  InstructionPtr cjalr = Decode16(0x1000, kCjalrX10);
  ASSERT_NE(cjalr, nullptr);
  EXPECT_EQ(cjalr->opcode(), static_cast<uint32_t>(OpcodeEnum::kCjalr));
  cjalr->Execute(nullptr);
  state_.AdvanceDelayLines();
  EXPECT_EQ(GetReg(RiscVState::kPcName), 0x2004);
  EXPECT_EQ(GetReg("x1"), 0x1002);

  // c.nop and c.ebreak.
  SetReg("x8", 0x2222);
  InstructionPtr cnop = Decode16(0x1000, kCnop);
  ASSERT_NE(cnop, nullptr);
  EXPECT_EQ(cnop->opcode(), static_cast<uint32_t>(OpcodeEnum::kCnop));
  cnop->Execute(nullptr);
  EXPECT_EQ(GetReg("x8"), 0x2222);

  bool trap_taken = false;
  uint64_t trap_code = 0;
  uint64_t trap_epc = 0;
  state_.set_on_trap([&](bool /*is_interrupt*/, uint64_t /*trap_value*/,
                         uint64_t code, uint64_t epc, const Instruction*) {
    trap_taken = true;
    trap_code = code;
    trap_epc = epc;
    return true;
  });
  InstructionPtr cebreak = Decode16(0x1000, kCebreak);
  ASSERT_NE(cebreak, nullptr);
  EXPECT_EQ(cebreak->opcode(), static_cast<uint32_t>(OpcodeEnum::kCebreak));
  cebreak->Execute(nullptr);
  EXPECT_TRUE(trap_taken);
  EXPECT_EQ(trap_code, *ExceptionCode::kBreakpoint);
  EXPECT_EQ(trap_epc, 0x1000);
}

TEST_F(RiscVZce64EncodingTest, RdZeroGetterRoutesToZeroLiteralAndX0Dest) {
  encoding_.ParseInstruction(kCnop);
  std::unique_ptr<SourceOperandInterface> rd_zero_src(encoding_.GetSource(
      SlotEnum::kRiscvZce64, 0, OpcodeEnum::kCaddi, SourceOpEnum::kRd, 0));
  ASSERT_NE(rd_zero_src, nullptr);
  EXPECT_EQ(rd_zero_src->AsUint64(0), 0);

  std::unique_ptr<DestinationOperandInterface> rd_zero_dst(
      encoding_.GetDestination(SlotEnum::kRiscvZce64, 0, OpcodeEnum::kCaddi,
                               DestOpEnum::kRd, 0, 0));
  ASSERT_NE(rd_zero_dst, nullptr);
  EXPECT_EQ(rd_zero_dst->AsString(), "zero");
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZcbByteLoadStoreBitOrder) {
  // CLB / CSB uimm2 bit order: bit 6 is uimm[0] (offset 1), bit 5 is uimm[1]
  // (offset 2).
  SetReg("x8", 0x3000);
  SetReg("x9", 0xaa);
  InstructionPtr sb1 = Decode16(0x1000, kCsbX9Off1X8);
  ASSERT_NE(sb1, nullptr);
  EXPECT_EQ(sb1->Source(1)->AsUint32(0), 1);
  sb1->Execute(nullptr);

  SetReg("x9", 0xbb);
  InstructionPtr sb2 = Decode16(0x1002, kCsbX9Off2X8);
  ASSERT_NE(sb2, nullptr);
  EXPECT_EQ(sb2->Source(1)->AsUint32(0), 2);
  sb2->Execute(nullptr);

  SetReg("x9", 0);
  InstructionPtr lbu1 = Decode16(0x1004, kClbuX9Off1X8);
  ASSERT_NE(lbu1, nullptr);
  EXPECT_EQ(lbu1->Source(1)->AsUint32(0), 1);
  ASSERT_NE(lbu1->child(), nullptr);
  EXPECT_EQ(lbu1->child()->Destination(0)->AsString(), "s1");
  lbu1->Execute(nullptr);
  EXPECT_EQ(GetReg("x9"), 0xaa);

  InstructionPtr lbu2 = Decode16(0x1006, kClbuX9Off2X8);
  ASSERT_NE(lbu2, nullptr);
  EXPECT_EQ(lbu2->Source(1)->AsUint32(0), 2);
  lbu2->Execute(nullptr);
  EXPECT_EQ(GetReg("x9"), 0xbb);
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZcbHalfwordLoadsAndStores) {
  SetReg("x8", 0x3000);
  SetReg("x9", 0xdead'beef'cafe'8001ULL);
  InstructionPtr sh2 = Decode16(0x1000, kCshX9Off2X8);
  ASSERT_NE(sh2, nullptr);
  EXPECT_EQ(sh2->opcode(), static_cast<uint32_t>(OpcodeEnum::kCSh));
  EXPECT_EQ(sh2->Source(1)->AsUint32(0), 2);
  sh2->Execute(nullptr);
  EXPECT_EQ(ReadMem<uint16_t>(0x3002), 0x8001U);

  SetReg("x9", 0xffff'ffff'ffff'ffffULL);
  InstructionPtr lhu2 = Decode16(0x1002, kClhuX9Off2X8);
  ASSERT_NE(lhu2, nullptr);
  EXPECT_EQ(lhu2->opcode(), static_cast<uint32_t>(OpcodeEnum::kCLhu));
  EXPECT_EQ(lhu2->Source(1)->AsUint32(0), 2);
  lhu2->Execute(nullptr);
  EXPECT_EQ(GetReg("x9"), 0x8001ULL);

  WriteMem<uint16_t>(0x3000, 0x8001U);
  SetReg("x9", 0);
  InstructionPtr lh0 = Decode16(0x1004, kClhX9Off0X8);
  ASSERT_NE(lh0, nullptr);
  EXPECT_EQ(lh0->opcode(), static_cast<uint32_t>(OpcodeEnum::kCLh));
  EXPECT_EQ(lh0->Source(1)->AsUint32(0), 0);
  lh0->Execute(nullptr);
  EXPECT_EQ(GetReg("x9"), 0xffff'ffff'ffff'8001ULL);
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZcbZextWUsesC3rs1) {
  SetReg("x9", 0xdead'beef'8765'4321ULL);
  InstructionPtr zextw = Decode16(0x100a, kCzextwX9);
  ASSERT_NE(zextw, nullptr);
  EXPECT_EQ(zextw->Source(0)->AsString(), "s1");
  EXPECT_EQ(zextw->Destination(0)->AsString(), "s1");
  zextw->Execute(nullptr);
  EXPECT_EQ(GetReg("x9"), 0x8765'4321ULL);
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZcbUnaryAluAndMul) {
  struct UnaryCase {
    absl::string_view name;
    uint16_t word;
    OpcodeEnum opcode;
    uint64_t init_val;
    uint64_t expected;
  };
  constexpr std::array<UnaryCase, 5> kCases = {{
      {"c_zext_b", kCzextbX9, OpcodeEnum::kCZextB, 0xdead'beef'ffff'ff80ULL,
       0x80ULL},
      {"c_sext_b", kCsextbX9, OpcodeEnum::kCSextB, 0x1234'0080ULL,
       0xffff'ffff'ffff'ff80ULL},
      {"c_zext_h", kCzexthX9, OpcodeEnum::kCZextH, 0xdead'beef'ffff'8001ULL,
       0x8001ULL},
      {"c_sext_h", kCsexthX9, OpcodeEnum::kCSextH, 0x1234'8001ULL,
       0xffff'ffff'ffff'8001ULL},
      {"c_not", kCnotX9, OpcodeEnum::kCNot, 0x0f0f'0f0f'0f0f'0f0fULL,
       0xf0f0'f0f0'f0f0'f0f0ULL},
  }};
  for (const UnaryCase& tc : kCases) {
    SCOPED_TRACE(tc.name);
    SetReg("x9", tc.init_val);
    InstructionPtr inst = Decode16(0x1000, tc.word);
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(inst->opcode(), static_cast<uint32_t>(tc.opcode));
    EXPECT_EQ(inst->Source(0)->AsString(), "s1");
    EXPECT_EQ(inst->Destination(0)->AsString(), "s1");
    inst->Execute(nullptr);
    EXPECT_EQ(GetReg("x9"), tc.expected);
  }

  SetReg("x9", 7);
  SetReg("x10", 0xffff'ffff'ffff'fffdULL);  // -3
  InstructionPtr mul = Decode16(0x1000, kCmulX9X10);
  ASSERT_NE(mul, nullptr);
  EXPECT_EQ(mul->opcode(), static_cast<uint32_t>(OpcodeEnum::kCMul));
  mul->Execute(nullptr);
  state_.AdvanceDelayLines();
  EXPECT_EQ(GetReg("x9"), 0xffff'ffff'ffff'ffebULL);  // -21
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZcmpPushAdjustsSp) {
  // cm.push {ra, s0, s1}, -48: RV64 rlist=6 stack_adj_base=32 + spimm6=16 =>
  // sp = 0x4000 - 48 = 0x3fd0.
  SetReg("x2", 0x4000);
  SetReg("x1", 0x5003);
  SetReg("x8", 0x1111);
  SetReg("x9", 0x2222);
  InstructionPtr push = Decode16(0x1000, kCmPushRlist6Spimm1);
  ASSERT_NE(push, nullptr);
  ASSERT_EQ(push->SourcesSize(), 6);
  EXPECT_EQ(push->Source(0)->AsString(), "sp");
  EXPECT_EQ(push->Source(1)->AsUint32(0), 16);
  EXPECT_EQ(push->Source(2)->AsUint32(0), 6);
  EXPECT_EQ(push->Source(3)->AsString(), "ra");
  EXPECT_EQ(push->Source(4)->AsString(), "s0");
  EXPECT_EQ(push->Source(5)->AsString(), "s1");
  EXPECT_EQ(push->Destination(0)->AsString(), "sp");
  push->Execute(nullptr);
  EXPECT_EQ(GetReg("x2"), 0x3fd0);
  EXPECT_EQ(ReadMem<uint64_t>(0x3fe8), 0x5003);
  EXPECT_EQ(ReadMem<uint64_t>(0x3ff0), 0x1111);
  EXPECT_EQ(ReadMem<uint64_t>(0x3ff8), 0x2222);
}

TEST_F(RiscVZce64EncodingTest, ZcmpListDestGetterHandlesEmptyLatencyVector) {
  encoding_.ParseInstruction(kCmPopretzRlist15Spimm3);
  std::vector<DestinationOperandInterface*> raw_dests =
      encoding_.GetDestinations(SlotEnum::kRiscvZce64, 0,
                                OpcodeEnum::kCmPopretz, ListDestOpEnum::kRlist,
                                0, {});
  std::vector<std::unique_ptr<DestinationOperandInterface>> empty_lat_dests;
  empty_lat_dests.reserve(raw_dests.size());
  for (DestinationOperandInterface* op : raw_dests) {
    empty_lat_dests.emplace_back(op);
  }
  ASSERT_EQ(empty_lat_dests.size(), 13);
  EXPECT_EQ(empty_lat_dests[0]->AsString(), "ra");
  EXPECT_EQ(empty_lat_dests[12]->AsString(), "s11");
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZcmpPopAndPopret) {
  // cm.pop {ra, s0}, 32: rlist=5 stack_adj_base=16 + spimm6=16 => sp = 0x4020.
  SetReg("x2", 0x4000);
  SetReg("x1", 0);
  SetReg("x8", 0);
  SetReg("x10", 0xdeadbeef);
  WriteMem<uint64_t>(0x4010, 0x1111);
  WriteMem<uint64_t>(0x4018, 0x2222);
  InstructionPtr pop = Decode16(0x1000, kCmPopRlist5Spimm1);
  ASSERT_NE(pop, nullptr);
  EXPECT_EQ(pop->opcode(), static_cast<uint32_t>(OpcodeEnum::kCmPop));
  pop->Execute(nullptr);
  EXPECT_EQ(GetReg("x1"), 0x1111);
  EXPECT_EQ(GetReg("x8"), 0x2222);
  EXPECT_EQ(GetReg("x2"), 0x4020);
  EXPECT_EQ(GetReg("x10"), 0xdeadbeef);

  // cm.popret {ra}, 16: rlist=4 stack_adj_base=16 + spimm6=0 => sp = 0x4010.
  SetReg("x2", 0x4000);
  SetReg("x1", 0);
  WriteMem<uint64_t>(0x4008, 0x5003);
  InstructionPtr popret = Decode16(0x1000, kCmPopretRlist4Spimm0);
  ASSERT_NE(popret, nullptr);
  EXPECT_EQ(popret->opcode(), static_cast<uint32_t>(OpcodeEnum::kCmPopret));
  popret->Execute(nullptr);
  state_.AdvanceDelayLines();
  EXPECT_EQ(GetReg("x1"), 0x5003);
  EXPECT_EQ(GetReg("x2"), 0x4010);
  EXPECT_EQ(GetReg("x10"), 0xdeadbeef);
  EXPECT_EQ(GetReg(RiscVState::kPcName), 0x5002);
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZcmpPopretzClearsA0AndBranches) {
  // cm.popretz {ra, s0..s11}, 160: rlist=15 stack_adj_base=112 + spimm6=48 =>
  // adjusted_sp = 0x4000 + 160 = 0x40a0; 13 regs occupy 0x4038..0x409f.
  SetReg("x2", 0x4000);
  SetReg("x1", 0);
  SetReg("x27", 0);
  SetReg("x10", 0xdeadbeef);
  WriteMem<uint64_t>(0x4038, 0x6003);
  WriteMem<uint64_t>(0x4098, 0x7777);

  InstructionPtr popretz = Decode16(0x1002, kCmPopretzRlist15Spimm3);
  ASSERT_NE(popretz, nullptr);
  // Sources: x2, spimm6, rlist (no unused x1 source).
  ASSERT_EQ(popretz->SourcesSize(), 3);
  EXPECT_EQ(popretz->Source(1)->AsUint32(0), 48);
  EXPECT_EQ(popretz->Source(2)->AsUint32(0), 15);
  // Destinations: 13 [rlist] + x2 + x10 + next_pc = 16.
  ASSERT_EQ(popretz->DestinationsSize(), 16);
  EXPECT_EQ(popretz->Destination(0)->AsString(), "ra");
  EXPECT_EQ(popretz->Destination(13)->AsString(), "sp");
  EXPECT_EQ(popretz->Destination(14)->AsString(), "a0");

  popretz->Execute(nullptr);
  state_.AdvanceDelayLines();

  EXPECT_EQ(GetReg("x1"), 0x6003);
  EXPECT_EQ(GetReg("x27"), 0x7777);
  EXPECT_EQ(GetReg("x2"), 0x40a0);
  EXPECT_EQ(GetReg("x10"), 0);
  EXPECT_EQ(GetReg(RiscVState::kPcName), 0x6002);
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZcmpMvsa01) {
  SetReg("x10", 0xaaaa);
  SetReg("x11", 0xbbbb);
  InstructionPtr mvsa01 = Decode16(0x1004, kCmMvsa01S0S2);
  ASSERT_NE(mvsa01, nullptr);
  EXPECT_EQ(mvsa01->Destination(0)->AsString(), "s0");
  EXPECT_EQ(mvsa01->Destination(1)->AsString(), "s2");
  mvsa01->Execute(nullptr);
  EXPECT_EQ(GetReg("x8"), 0xaaaa);
  EXPECT_EQ(GetReg("x18"), 0xbbbb);
}

TEST_F(RiscVZce64EncodingTest, DecodeAndExecuteZcmpMva01s) {
  SetReg("x9", 0xcccc);
  SetReg("x19", 0xdddd);
  InstructionPtr mva01s = Decode16(0x1006, kCmMva01sS1S3);
  ASSERT_NE(mva01s, nullptr);
  EXPECT_EQ(mva01s->Source(0)->AsString(), "s1");
  EXPECT_EQ(mva01s->Source(1)->AsString(), "s3");
  mva01s->Execute(nullptr);
  EXPECT_EQ(GetReg("x10"), 0xcccc);
  EXPECT_EQ(GetReg("x11"), 0xdddd);
}

TEST_F(RiscVZce64EncodingTest,
       DecodeAndExecuteZcmtJtUpdatesPcWithoutWritingRa) {
  state_.jvt()->Set(static_cast<uint64_t>(0x6000));
  // Entry 5 is at 0x6000 + 5 * 8 == 0x6028.
  WriteMem<uint64_t>(0x6028, 0x7003);
  SetReg("x1", 0x1234);

  InstructionPtr jt = Decode16(0x1000, kCmJtIdx5);
  ASSERT_NE(jt, nullptr);
  EXPECT_EQ(jt->opcode(), static_cast<uint32_t>(OpcodeEnum::kCmJt));
  EXPECT_EQ(jt->Source(0)->AsUint32(0), 5);
  jt->Execute(nullptr);
  state_.AdvanceDelayLines();

  EXPECT_EQ(GetReg(RiscVState::kPcName), 0x7002);
  EXPECT_EQ(GetReg("x1"), 0x1234);
}

TEST_F(RiscVZce64EncodingTest,
       DecodeAndExecuteZcmtJaltClearsTargetLsbAndWritesRa) {
  state_.jvt()->Set(static_cast<uint64_t>(0x6000));
  auto* db = state_.db_factory()->Allocate<uint64_t>(1);
  db->Set<uint64_t>(0, 0x9003);
  // Entry 35 is at 0x6000 + 35 * 8 == 0x6118.
  state_.StoreMemory(nullptr, 0x6118, db);
  db->DecRef();

  InstructionPtr jalt = Decode16(0x1008, kCmJaltIdx35);
  ASSERT_NE(jalt, nullptr);
  EXPECT_EQ(jalt->Source(0)->AsUint32(0), 35);
  EXPECT_EQ(jalt->Destination(1)->AsString(), "ra");
  jalt->Execute(nullptr);
  state_.AdvanceDelayLines();
  EXPECT_EQ(GetReg(RiscVState::kPcName), 0x9002);
  EXPECT_EQ(GetReg("x1"), 0x100a);
}

}  // namespace
