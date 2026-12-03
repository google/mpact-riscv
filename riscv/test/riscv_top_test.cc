// Copyright 2023 Google LLC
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

#include "riscv/riscv_top.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "googlemock/include/gmock/gmock.h"
#include "googletest/include/gtest/gtest.h"
#include "mpact/sim/generic/core_debug_interface.h"
#include "mpact/sim/generic/data_buffer.h"
#include "mpact/sim/generic/decoder_interface.h"
#include "mpact/sim/generic/instruction.h"
#include "mpact/sim/generic/ref_count.h"
#include "mpact/sim/generic/type_helpers.h"
#include "mpact/sim/util/memory/flat_demand_memory.h"
#include "mpact/sim/util/memory/memory_interface.h"
#include "mpact/sim/util/memory/memory_watcher.h"
#include "mpact/sim/util/program_loader/elf_program_loader.h"
#include "riscv/riscv32_decoder.h"
#include "riscv/riscv32_htif_semihost.h"
#include "riscv/riscv64_decoder.h"
#include "riscv/riscv_arm_semihost.h"
#include "riscv/riscv_register.h"
#include "riscv/riscv_register_aliases.h"
#include "riscv/riscv_state.h"

namespace {

using ::mpact::sim::generic::operator*;  // NOLINT: is used below (clang error).

#ifndef EXPECT_OK
#define EXPECT_OK(x) EXPECT_TRUE(x.ok())
#endif

using ::mpact::sim::generic::DecoderInterface;
using ::mpact::sim::generic::Instruction;
using ::mpact::sim::riscv::RiscV32Decoder;
using ::mpact::sim::riscv::RiscV64Decoder;
using ::mpact::sim::riscv::RiscVArmSemihost;
using ::mpact::sim::riscv::RiscVFPState;
using ::mpact::sim::riscv::RiscVState;
using ::mpact::sim::riscv::RiscVTop;
using ::mpact::sim::riscv::RiscVXlen;
using ::mpact::sim::riscv::RV32Register;
using ::mpact::sim::riscv::RV64Register;
using ::mpact::sim::riscv::RVFpRegister;
using ::mpact::sim::util::FlatDemandMemory;

using HaltReason = ::mpact::sim::generic::CoreDebugInterface::HaltReason;
constexpr char kHtifFileName[] = "hello_world.elf";
constexpr char kArmFileName[] = "hello_world_arm.elf";
constexpr char kArm64FileName[] = "hello_world_64.elf";

// The depot path to the test directory.
constexpr char kDepotPath[] = "riscv/test/";

// Helper function to get symbol addresses from the loader.
static bool GetMagicAddresses(
    mpact::sim::util::ElfProgramLoader* loader,
    mpact::sim::riscv::RiscV32HtifSemiHost::SemiHostAddresses* magic) {
  auto result = loader->GetSymbol("tohost_ready");
  if (!result.ok()) return false;
  magic->tohost_ready = result.value().first;

  result = loader->GetSymbol("tohost");
  if (!result.ok()) return false;
  magic->tohost = result.value().first;

  result = loader->GetSymbol("fromhost_ready");
  if (!result.ok()) return false;
  magic->fromhost_ready = result.value().first;

  result = loader->GetSymbol("fromhost");
  if (!result.ok()) return false;
  magic->fromhost = result.value().first;

  return true;
}

// Helper RAII style class for setting up HTIF semihosting.
class HtifSemihostSetup {
 public:
  HtifSemihostSetup(RiscVTop* top, mpact::sim::util::ElfProgramLoader* loader,
                    mpact::sim::util::MemoryInterface* memory)
      : memory_(memory), state_(top->state()) {
    mpact::sim::riscv::RiscV32HtifSemiHost::SemiHostAddresses magic;
    if (GetMagicAddresses(loader, &magic)) {
      watcher_ = new mpact::sim::util::MemoryWatcher(memory);
      semihost_ = new mpact::sim::riscv::RiscV32HtifSemiHost(
          watcher_, memory, magic,
          [top]() {
            top->RequestHalt(RiscVTop::HaltReason::kSemihostHaltRequest,
                             nullptr);
          },
          [top](std::string) {
            top->RequestHalt(RiscVTop::HaltReason::kSemihostHaltRequest,
                             nullptr);
          });
      top->state()->set_memory(watcher_);
    }
  }

  ~HtifSemihostSetup() {
    state_->set_memory(memory_);
    delete semihost_;
    delete watcher_;
  }

 private:
  mpact::sim::util::MemoryInterface* memory_ = nullptr;
  mpact::sim::riscv::RiscVState* state_ = nullptr;
  mpact::sim::util::MemoryWatcher* watcher_ = nullptr;
  mpact::sim::riscv::RiscV32HtifSemiHost* semihost_ = nullptr;
};

// Helper RAII style class for setting up ARM semihosting.
class ArmSemihostSetup {
 public:
  explicit ArmSemihostSetup(RiscVTop* top,
                            mpact::sim::util::MemoryInterface* memory) {
    auto xlen = top->state()->xlen();
    if (xlen == RiscVXlen::RV64) {
      semihost_ = new RiscVArmSemihost(RiscVArmSemihost::BitWidth::kWord64,
                                       memory, memory);
    } else {
      semihost_ = new RiscVArmSemihost(RiscVArmSemihost::BitWidth::kWord32,
                                       memory, memory);
    }
    auto semihost = semihost_;
    top->state()->AddEbreakHandler([semihost,
                                    top](const Instruction* inst) -> bool {
      if (semihost->IsSemihostingCall(inst)) {
        semihost->OnEBreak(inst);
      } else {
        top->RequestHalt(RiscVTop::HaltReason::kSoftwareBreakpoint, nullptr);
      }
      return true;
    });
    semihost_->set_exit_callback([top]() {
      top->RequestHalt(RiscVTop::HaltReason::kSemihostHaltRequest, nullptr);
    });
  }

  ~ArmSemihostSetup() { delete semihost_; }

 private:
  mpact::sim::riscv::RiscVArmSemihost* semihost_ = nullptr;
};

class RiscVTopTest : public testing::Test {
 protected:
  RiscVTopTest() {
    memory_ = new FlatDemandMemory();
    state_ = new RiscVState("RV32", RiscVXlen::RV32, memory_);
    fp_state_ = new RiscVFPState(state_->csr_set(), state_);
    state_->set_rv_fp(fp_state_);
    decoder_ = new RiscV32Decoder(state_, memory_);

    // Make sure the architectural and abi register aliases are added.
    std::string reg_name;
    for (int i = 0; i < 32; i++) {
      reg_name = absl::StrCat(RiscVState::kXregPrefix, i);
      (void)state_->AddRegister<RV32Register>(reg_name);
      (void)state_->AddRegisterAlias<RV32Register>(
          reg_name, ::mpact::sim::riscv::kXRegisterAliases[i]);
    }
    for (int i = 0; i < 32; i++) {
      reg_name = absl::StrCat(RiscVState::kFregPrefix, i);
      (void)state_->AddRegister<RVFpRegister>(reg_name);
      (void)state_->AddRegisterAlias<RVFpRegister>(
          reg_name, ::mpact::sim::riscv::kFRegisterAliases[i]);
    }

    riscv_top_ = new RiscVTop("RV32", state_, decoder_);
    // Set up the elf loader.
    loader_ = new mpact::sim::util::ElfProgramLoader(memory_);
  }

  ~RiscVTopTest() override {
    delete loader_;
    delete decoder_;
    delete fp_state_;
    delete riscv_top_;
    delete state_;
    delete memory_;
  }

  void LoadFile(const std::string file_name) {
    const std::string input_file_name =
        absl::StrCat(kDepotPath, "testfiles/", file_name);
    auto result = loader_->LoadProgram(input_file_name);
    CHECK_OK(result);
    entry_point_ = result.value();
  }

  uint64_t entry_point_;
  RiscVTop* riscv_top_ = nullptr;
  mpact::sim::util::ElfProgramLoader* loader_ = nullptr;
  FlatDemandMemory* memory_ = nullptr;
  RiscVState* state_ = nullptr;
  RiscVFPState* fp_state_ = nullptr;
  DecoderInterface* decoder_ = nullptr;
};

// Runs the program from beginning to end using HTIF semihosting.
TEST_F(RiscVTopTest, RunProgramHtif) {
  LoadFile(kHtifFileName);
  HtifSemihostSetup htif_semihost(riscv_top_, loader_, memory_);
  testing::internal::CaptureStdout();
  EXPECT_OK(riscv_top_->WriteRegister("pc", entry_point_));
  // Initialize stack pointer.
  EXPECT_OK(riscv_top_->WriteRegister("sp", 0x200000));
  EXPECT_OK(riscv_top_->Run());
  EXPECT_OK(riscv_top_->Wait());
  auto halt_result = riscv_top_->GetLastHaltReason();
  CHECK_OK(halt_result);
  EXPECT_EQ(static_cast<int>(halt_result.value()),
            static_cast<int>(HaltReason::kSemihostHaltRequest));
  const std::string stdout_str = testing::internal::GetCapturedStdout();
  EXPECT_EQ("Arch: RV32\nHello World!\n", stdout_str);
}

// Runs the program from beginning to end using ARM semihosting.
TEST_F(RiscVTopTest, RunProgramArm) {
  LoadFile(kArmFileName);
  ArmSemihostSetup arm_semihost(riscv_top_, memory_);
  testing::internal::CaptureStdout();
  EXPECT_OK(riscv_top_->WriteRegister("pc", entry_point_));
  // Initialize stack pointer.
  EXPECT_OK(riscv_top_->WriteRegister("sp", 0x200000));
  EXPECT_OK(riscv_top_->Run());
  EXPECT_OK(riscv_top_->Wait());
  auto halt_result = riscv_top_->GetLastHaltReason();
  CHECK_OK(halt_result);
  EXPECT_EQ(static_cast<int>(halt_result.value()),
            static_cast<int>(HaltReason::kSemihostHaltRequest));
  const std::string stdout_str = testing::internal::GetCapturedStdout();
  EXPECT_EQ("Hello World! 5\n", stdout_str);
}

// Steps through the program from beginning to end.
TEST_F(RiscVTopTest, StepProgramHtif) {
  LoadFile(kHtifFileName);
  HtifSemihostSetup htif_semihost(riscv_top_, loader_, memory_);
  testing::internal::CaptureStdout();
  EXPECT_OK(riscv_top_->WriteRegister("pc", entry_point_));
  // Initialize stack pointer.
  EXPECT_OK(riscv_top_->WriteRegister("sp", 0x200000));

  auto res = riscv_top_->Step(10000);
  EXPECT_OK(res.status());
  auto halt_result = riscv_top_->GetLastHaltReason();
  CHECK_OK(halt_result);
  EXPECT_EQ(static_cast<int>(halt_result.value()),
            static_cast<int>(HaltReason::kSemihostHaltRequest));

  EXPECT_EQ("Arch: RV32\nHello World!\n",
            testing::internal::GetCapturedStdout());
}

// Steps through the program from beginning to end.
TEST_F(RiscVTopTest, StepProgramArm) {
  LoadFile(kArmFileName);
  ArmSemihostSetup arm_semihost(riscv_top_, memory_);
  testing::internal::CaptureStdout();
  EXPECT_OK(riscv_top_->WriteRegister("pc", entry_point_));
  // Initialize stack pointer.
  EXPECT_OK(riscv_top_->WriteRegister("sp", 0x200000));

  auto res = riscv_top_->Step(10000);
  EXPECT_OK(res.status());
  auto halt_result = riscv_top_->GetLastHaltReason();
  CHECK_OK(halt_result);
  EXPECT_EQ(static_cast<int>(halt_result.value()),
            static_cast<int>(HaltReason::kSemihostHaltRequest));

  EXPECT_EQ("Hello World! 5\n", testing::internal::GetCapturedStdout());
}

// Sets/Clears breakpoints without executing the program.
TEST_F(RiscVTopTest, SetAndClearBreakpoint) {
  LoadFile(kHtifFileName);
  auto result = loader_->GetSymbol("printf");
  EXPECT_OK(result);
  auto address = result.value().first;
  EXPECT_EQ(riscv_top_->ClearSwBreakpoint(address).code(),
            absl::StatusCode::kNotFound);
  EXPECT_OK(riscv_top_->SetSwBreakpoint(address));
  EXPECT_EQ(riscv_top_->SetSwBreakpoint(address).code(),
            absl::StatusCode::kAlreadyExists);
  EXPECT_OK(riscv_top_->ClearSwBreakpoint(address));
  EXPECT_EQ(riscv_top_->ClearSwBreakpoint(address).code(),
            absl::StatusCode::kNotFound);
  EXPECT_OK(riscv_top_->SetSwBreakpoint(address));
  EXPECT_OK(riscv_top_->ClearAllSwBreakpoints());
  EXPECT_EQ(riscv_top_->ClearSwBreakpoint(address).code(),
            absl::StatusCode::kNotFound);
}

// Runs program with breakpint at printf with htif semihosting.
TEST_F(RiscVTopTest, RunWithBreakpointHtif) {
  LoadFile(kHtifFileName);
  HtifSemihostSetup htif_semihost(riscv_top_, loader_, memory_);
  // Set breakpoint at printf.
  auto result = loader_->GetSymbol("printf");
  EXPECT_OK(result);
  auto address = result.value().first;
  EXPECT_OK(riscv_top_->SetSwBreakpoint(address));
  EXPECT_OK(riscv_top_->WriteRegister("pc", entry_point_));
  // Initialize stack pointer.
  EXPECT_OK(riscv_top_->WriteRegister("sp", 0x200000));

  // Run to printf. Capture stdout
  testing::internal::CaptureStdout();
  EXPECT_OK(riscv_top_->Run());
  EXPECT_OK(riscv_top_->Wait());
  // Should be stopped at breakpoint, but nothing printed.
  auto halt_result = riscv_top_->GetLastHaltReason();
  CHECK_OK(halt_result);
  EXPECT_EQ(static_cast<int>(halt_result.value()),
            static_cast<int>(HaltReason::kSoftwareBreakpoint));
  EXPECT_EQ(testing::internal::GetCapturedStdout().size(), 0);

  // Run to printf. Capture stdout.
  testing::internal::CaptureStdout();
  EXPECT_OK(riscv_top_->Run());
  EXPECT_OK(riscv_top_->Wait());
  // Should be stopped at breakpoint. Captured 'Arch: RV32\n'.
  halt_result = riscv_top_->GetLastHaltReason();
  CHECK_OK(halt_result);
  EXPECT_EQ(static_cast<int>(halt_result.value()),
            static_cast<int>(HaltReason::kSoftwareBreakpoint));
  EXPECT_STREQ("Arch: RV32\n", testing::internal::GetCapturedStdout().c_str());

  // Run to the end of the program, and capture stdout.
  testing::internal::CaptureStdout();
  EXPECT_OK(riscv_top_->Run());
  EXPECT_OK(riscv_top_->Wait());
  // Should be stopped due to semihost halt request. Captured 'Hello World!
  // 5\n'.
  halt_result = riscv_top_->GetLastHaltReason();
  CHECK_OK(halt_result);
  EXPECT_EQ(static_cast<int>(halt_result.value()),
            static_cast<int>(HaltReason::kSemihostHaltRequest));
  EXPECT_EQ("Hello World!\n", testing::internal::GetCapturedStdout());
}

// Runs program with breakpint at printf with arm semihosting.
TEST_F(RiscVTopTest, RunWithBreakpointArm) {
  LoadFile(kArmFileName);
  ArmSemihostSetup arm_semihost(riscv_top_, memory_);
  // Set breakpoint at printf.
  auto result = loader_->GetSymbol("printf");
  EXPECT_OK(result);
  auto address = result.value().first;
  EXPECT_OK(riscv_top_->SetSwBreakpoint(address));
  EXPECT_OK(riscv_top_->WriteRegister("pc", entry_point_));
  // Initialize stack pointer.
  EXPECT_OK(riscv_top_->WriteRegister("sp", 0x200000));

  // Run to printf. Capture stdout.
  testing::internal::CaptureStdout();
  EXPECT_OK(riscv_top_->Run());
  EXPECT_OK(riscv_top_->Wait());

  // Should be stopped at breakpoint, but nothing printed.
  auto halt_result = riscv_top_->GetLastHaltReason();
  CHECK_OK(halt_result);
  EXPECT_EQ(static_cast<int>(halt_result.value()),
            static_cast<int>(HaltReason::kSoftwareBreakpoint));
  EXPECT_EQ(testing::internal::GetCapturedStdout().size(), 0);

  // Run to the end of the program. Capture stdout.
  testing::internal::CaptureStdout();
  EXPECT_OK(riscv_top_->Run());
  EXPECT_OK(riscv_top_->Wait());

  // Should be stopped due to semihost halt request. Captured 'Hello World!
  // 5\n'.
  halt_result = riscv_top_->GetLastHaltReason();
  CHECK_OK(halt_result);
  EXPECT_EQ(static_cast<int>(halt_result.value()),
            static_cast<int>(HaltReason::kSemihostHaltRequest));
  EXPECT_EQ("Hello World! 5\n", testing::internal::GetCapturedStdout());
}

// Memory read/write test.
TEST_F(RiscVTopTest, Memory) {
  uint8_t byte_data = 0xab;
  uint16_t half_data = 0xabcd;
  uint32_t word_data = 0xba5eba11;
  uint64_t dword_data = 0x5ca1ab1e'0ddball;
  EXPECT_OK(riscv_top_->WriteMemory(0x1000, &byte_data, sizeof(byte_data)));
  EXPECT_OK(riscv_top_->WriteMemory(0x1004, &half_data, sizeof(half_data)));
  EXPECT_OK(riscv_top_->WriteMemory(0x1008, &word_data, sizeof(word_data)));
  EXPECT_OK(riscv_top_->WriteMemory(0x1010, &dword_data, sizeof(dword_data)));

  uint8_t byte_value;
  uint16_t half_value;
  uint32_t word_value;
  uint64_t dword_value;

  EXPECT_OK(riscv_top_->ReadMemory(0x1000, &byte_value, sizeof(byte_value)));
  EXPECT_OK(riscv_top_->ReadMemory(0x1004, &half_value, sizeof(half_value)));
  EXPECT_OK(riscv_top_->ReadMemory(0x1008, &word_value, sizeof(word_value)));
  EXPECT_OK(riscv_top_->ReadMemory(0x1010, &dword_value, sizeof(dword_value)));

  EXPECT_EQ(byte_data, byte_value);
  EXPECT_EQ(half_data, half_value);
  EXPECT_EQ(word_data, word_value);
  EXPECT_EQ(dword_data, dword_value);

  EXPECT_OK(riscv_top_->ReadMemory(0x1000, &byte_value, sizeof(byte_value)));
  EXPECT_OK(riscv_top_->ReadMemory(0x1000, &half_value, sizeof(half_value)));
  EXPECT_OK(riscv_top_->ReadMemory(0x1000, &word_value, sizeof(word_value)));
  EXPECT_OK(riscv_top_->ReadMemory(0x1000, &dword_value, sizeof(dword_value)));

  EXPECT_EQ(byte_data, byte_value);
  EXPECT_EQ(byte_data, half_value);
  EXPECT_EQ(byte_data, word_value);
  EXPECT_EQ(0x0000'abcd'0000'00ab, dword_value);
}

// Register name test.
TEST_F(RiscVTopTest, RegisterNames) {
  // Test x-names and numbers.
  uint32_t word_value;
  for (int i = 0; i < 32; i++) {
    std::string name = absl::StrCat("x", i);
    auto result = riscv_top_->ReadRegister(name);
    EXPECT_OK(result.status());
    word_value = result.value();
    EXPECT_OK(riscv_top_->WriteRegister(name, word_value));
  }
  // Test d-names and numbers.
  uint64_t dword_value;
  for (int i = 0; i < 32; i++) {
    std::string name = absl::StrCat("f", i);
    auto result = riscv_top_->ReadRegister(name);
    EXPECT_OK(result.status());
    dword_value = result.value();
    EXPECT_OK(riscv_top_->WriteRegister(name, dword_value));
  }
  // Not found.
  EXPECT_EQ(riscv_top_->ReadRegister("x32").status().code(),
            absl::StatusCode::kNotFound);
  EXPECT_EQ(riscv_top_->WriteRegister("x32", word_value).code(),
            absl::StatusCode::kNotFound);
  // Aliases.
  for (auto& [name, alias] : {std::tuple<std::string, std::string>{"x1", "ra"},
                              {"x4", "tp"},
                              {"x8", "s0"}}) {
    uint32_t write_value = 0xba5eba11;
    EXPECT_OK(riscv_top_->WriteRegister(name, write_value));
    uint32_t read_value;
    auto result = riscv_top_->ReadRegister(alias);
    EXPECT_OK(result.status());
    read_value = result.value();
    EXPECT_EQ(read_value, write_value);
  }
}

// Directly read/write the memory addresses that are out-of-bound.
TEST_F(RiscVTopTest, ReadWriteOutOfBoundMemory) {
  // Set the machine to have 16-byte memory
  constexpr uint64_t kTestMemerySize = 0x10;
  constexpr uint64_t kMaxPhysicalAddress = kTestMemerySize - 1;
  constexpr uint64_t kBinaryAddress = 0;
  riscv_top_->state()->set_max_physical_address(kMaxPhysicalAddress);
  uint8_t mem_bytes[kTestMemerySize + 4] = {0};
  // Read the memory with the length greater than the physical memory size. The
  // read operation is successful within the physical memory size range.
  auto result =
      riscv_top_->ReadMemory(kBinaryAddress, mem_bytes, sizeof(mem_bytes));
  EXPECT_OK(result);
  EXPECT_EQ(result.value(), kTestMemerySize);
  // Read at the maximum physical address, so only one byte can be read.
  result =
      riscv_top_->ReadMemory(kMaxPhysicalAddress, mem_bytes, sizeof(mem_bytes));
  EXPECT_OK(result);
  EXPECT_EQ(result.value(), 1);
  // Read the memory with the staring address out of the physical memory range.
  // The read operation returns error.
  result =
      riscv_top_->ReadMemory(kTestMemerySize + 4, mem_bytes, sizeof(mem_bytes));
  EXPECT_FALSE(result.ok());

  // Write the memory with the length greater than the physical memory size. The
  // write operation is successful within the physical memory size range.
  result =
      riscv_top_->WriteMemory(kBinaryAddress, mem_bytes, sizeof(mem_bytes));
  EXPECT_OK(result);
  EXPECT_EQ(result.value(), kTestMemerySize);
  // Write at the maximum physical address, so only one byte can be written.
  result = riscv_top_->WriteMemory(kMaxPhysicalAddress, mem_bytes,
                                   sizeof(mem_bytes));
  EXPECT_OK(result);
  EXPECT_EQ(result.value(), 1);

  // Write the memory with the staring address out of the physical memory range.
  // The write operation returns error.
  result = riscv_top_->WriteMemory(kTestMemerySize + 4, mem_bytes,
                                   sizeof(mem_bytes));
  EXPECT_FALSE(result.ok());
}

// Wrapping MemoryInterface test double that forwards all calls to a backing
// MemoryInterface while recording per-call (address, byte_size) pairs for
// single-address Load and Store invocations.
class RecordingMemoryInterface : public mpact::sim::util::MemoryInterface {
 public:
  explicit RecordingMemoryInterface(mpact::sim::util::MemoryInterface* backing)
      : backing_(backing) {}

  void Load(uint64_t address, mpact::sim::generic::DataBuffer* db,
            Instruction* inst,
            mpact::sim::generic::ReferenceCount* context) override {
    load_calls_.emplace_back(address, db->Get<uint8_t>().size());
    backing_->Load(address, db, inst, context);
  }

  void Load(mpact::sim::generic::DataBuffer* address_db,
            mpact::sim::generic::DataBuffer* mask_db, int el_size,
            mpact::sim::generic::DataBuffer* db, Instruction* inst,
            mpact::sim::generic::ReferenceCount* context) override {
    backing_->Load(address_db, mask_db, el_size, db, inst, context);
  }

  void Store(uint64_t address, mpact::sim::generic::DataBuffer* db) override {
    store_calls_.emplace_back(address, db->Get<uint8_t>().size());
    backing_->Store(address, db);
  }

  void Store(mpact::sim::generic::DataBuffer* address_db,
             mpact::sim::generic::DataBuffer* mask_db, int el_size,
             mpact::sim::generic::DataBuffer* db) override {
    backing_->Store(address_db, mask_db, el_size, db);
  }

  void ClearCalls() {
    load_calls_.clear();
    store_calls_.clear();
  }

  const std::vector<std::pair<uint64_t, size_t>>& load_calls() const {
    return load_calls_;
  }
  const std::vector<std::pair<uint64_t, size_t>>& store_calls() const {
    return store_calls_;
  }

 private:
  mpact::sim::util::MemoryInterface* backing_;
  std::vector<std::pair<uint64_t, size_t>> load_calls_;
  std::vector<std::pair<uint64_t, size_t>> store_calls_;
};

// Verify ReadMemory/WriteMemory handle zero length, out-of-bounds precedence,
// null buffers, max architectural physical address clamping, and multi-chunk
// (>= 4 MiB) transfers, asserting the exact MemoryInterface chunk call
// sequences.
TEST_F(RiscVTopTest, ReadWriteMemoryValidationAndChunking) {
  RecordingMemoryInterface recording_memory(memory_);
  mpact::sim::util::MemoryInterface* orig_memory = state_->memory();
  state_->set_memory(&recording_memory);

  uint8_t dummy = 0x5A;
  // Zero-length transfers succeed immediately without touching memory or
  // dereferencing buffer.
  auto res = riscv_top_->WriteMemory(0x1000, &dummy, 0);
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), 0);
  res = riscv_top_->WriteMemory(0x1000, nullptr, 0);
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), 0);
  res = riscv_top_->ReadMemory(0x1000, &dummy, 0);
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), 0);
  res = riscv_top_->ReadMemory(0x1000, nullptr, 0);
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), 0);
  EXPECT_THAT(recording_memory.load_calls(), testing::IsEmpty());
  EXPECT_THAT(recording_memory.store_calls(), testing::IsEmpty());

  // Out-of-bounds address validation takes precedence over length == 0.
  const uint64_t oob_addr = riscv_top_->state()->max_physical_address() + 1;
  EXPECT_EQ(riscv_top_->WriteMemory(oob_addr, &dummy, 0).status().code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(riscv_top_->ReadMemory(oob_addr, &dummy, 0).status().code(),
            absl::StatusCode::kInvalidArgument);

  // Null buffer with non-zero length returns InvalidArgumentError without
  // issuing any Load/Store calls.
  EXPECT_EQ(riscv_top_->WriteMemory(0x1000, nullptr, 4).status().code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(riscv_top_->ReadMemory(0x1000, nullptr, 4).status().code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(recording_memory.load_calls(), testing::IsEmpty());
  EXPECT_THAT(recording_memory.store_calls(), testing::IsEmpty());

  // Architectural max physical address (RiscVState clamps UINT64_MAX to the
  // architecture's physical address width): writing/reading at address 0
  // succeeds and accessing at max_physical_address clamps to 1 byte.
  riscv_top_->state()->set_max_physical_address(
      std::numeric_limits<uint64_t>::max());
  const uint64_t max_addr = riscv_top_->state()->max_physical_address();
  uint32_t write_val = 0xDEADBEEF;
  uint32_t read_val = 0;
  res = riscv_top_->WriteMemory(0, &write_val, sizeof(write_val));
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), sizeof(write_val));
  res = riscv_top_->ReadMemory(0, &read_val, sizeof(read_val));
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), sizeof(read_val));
  EXPECT_EQ(read_val, write_val);

  recording_memory.ClearCalls();
  uint8_t top_bytes[4] = {0x7C, 0x11, 0x22, 0x33};
  uint8_t read_top[4] = {0};
  res = riscv_top_->WriteMemory(max_addr, top_bytes, sizeof(top_bytes));
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), 1);
  res = riscv_top_->ReadMemory(max_addr, read_top, sizeof(read_top));
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), 1);
  EXPECT_EQ(read_top[0], 0x7C);
  EXPECT_THAT(recording_memory.store_calls(),
              testing::ElementsAre(testing::Pair(max_addr, 1)));
  EXPECT_THAT(recording_memory.load_calls(),
              testing::ElementsAre(testing::Pair(max_addr, 1)));

  // Multi-chunk transfer crossing the 4 MiB chunk boundary with a partial tail.
  constexpr size_t kChunkSize = 4 * 1024 * 1024;
  constexpr size_t kTailSize = 137;
  constexpr size_t kMultiChunkSize = kChunkSize + kTailSize;
  constexpr uint64_t kBaseAddr = 0x100000;
  std::vector<uint8_t> src(kMultiChunkSize);
  for (size_t i = 0; i < kMultiChunkSize; ++i) {
    src[i] = static_cast<uint8_t>((i * 31 + 7) & 0xFF);
  }
  recording_memory.ClearCalls();
  res = riscv_top_->WriteMemory(kBaseAddr, src.data(), src.size());
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), kMultiChunkSize);
  EXPECT_THAT(
      recording_memory.store_calls(),
      testing::ElementsAre(testing::Pair(kBaseAddr, kChunkSize),
                           testing::Pair(kBaseAddr + kChunkSize, kTailSize)));

  std::vector<uint8_t> dst(kMultiChunkSize, 0);
  res = riscv_top_->ReadMemory(kBaseAddr, dst.data(), dst.size());
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), kMultiChunkSize);
  EXPECT_EQ(dst, src);
  EXPECT_THAT(
      recording_memory.load_calls(),
      testing::ElementsAre(testing::Pair(kBaseAddr, kChunkSize),
                           testing::Pair(kBaseAddr + kChunkSize, kTailSize)));

  // Exact chunk-size multiple (8 MiB = 2 full chunks, 0-byte remainder).
  constexpr size_t kExactMultipleSize = 2 * kChunkSize;
  std::vector<uint8_t> exact_src(kExactMultipleSize);
  for (size_t i = 0; i < kExactMultipleSize; ++i) {
    exact_src[i] = static_cast<uint8_t>((i * 17 + 3) & 0xFF);
  }
  recording_memory.ClearCalls();
  res = riscv_top_->WriteMemory(kBaseAddr, exact_src.data(), exact_src.size());
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), kExactMultipleSize);
  EXPECT_THAT(
      recording_memory.store_calls(),
      testing::ElementsAre(testing::Pair(kBaseAddr, kChunkSize),
                           testing::Pair(kBaseAddr + kChunkSize, kChunkSize)));

  std::vector<uint8_t> exact_dst(kExactMultipleSize, 0);
  res = riscv_top_->ReadMemory(kBaseAddr, exact_dst.data(), exact_dst.size());
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), kExactMultipleSize);
  EXPECT_EQ(exact_dst, exact_src);
  EXPECT_THAT(
      recording_memory.load_calls(),
      testing::ElementsAre(testing::Pair(kBaseAddr, kChunkSize),
                           testing::Pair(kBaseAddr + kChunkSize, kChunkSize)));

  // Multi-chunk transfer clamped mid-second-chunk against max_physical_address.
  constexpr size_t kClampedTail = 101;
  constexpr size_t kClampedLen = kChunkSize + kClampedTail;
  constexpr size_t kRequestedLen = kChunkSize + 512;
  riscv_top_->state()->set_max_physical_address(kBaseAddr + kClampedLen - 1);
  std::vector<uint8_t> clamped_src(kRequestedLen);
  for (size_t i = 0; i < kRequestedLen; ++i) {
    clamped_src[i] = static_cast<uint8_t>((i * 13 + 5) & 0xFF);
  }
  recording_memory.ClearCalls();
  res = riscv_top_->WriteMemory(kBaseAddr, clamped_src.data(),
                                clamped_src.size());
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), kClampedLen);
  EXPECT_THAT(recording_memory.store_calls(),
              testing::ElementsAre(
                  testing::Pair(kBaseAddr, kChunkSize),
                  testing::Pair(kBaseAddr + kChunkSize, kClampedTail)));

  constexpr uint8_t kSentinel = 0xAA;
  std::vector<uint8_t> clamped_dst(kRequestedLen, kSentinel);
  res =
      riscv_top_->ReadMemory(kBaseAddr, clamped_dst.data(), clamped_dst.size());
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), kClampedLen);
  EXPECT_THAT(recording_memory.load_calls(),
              testing::ElementsAre(
                  testing::Pair(kBaseAddr, kChunkSize),
                  testing::Pair(kBaseAddr + kChunkSize, kClampedTail)));
  for (size_t i = 0; i < kClampedLen; ++i) {
    ASSERT_EQ(clamped_dst[i], clamped_src[i]) << "mismatch at offset " << i;
  }
  for (size_t i = kClampedLen; i < kRequestedLen; ++i) {
    ASSERT_EQ(clamped_dst[i], kSentinel) << "overwrote past clamp at " << i;
  }

  state_->set_memory(orig_memory);
}

// Verify ReadMemory and WriteMemory bypass MemoryWatcher data watchpoints for
// both single-chunk and multi-chunk (> 4 MiB) transfers without clobbering
// halt reason or watchpoint state, while normal core accesses through
// state_->memory() still trigger watchpoints.
TEST_F(RiscVTopTest, ReadWriteMemoryBypassesDataWatchpoints) {
  using ::mpact::sim::generic::AccessType;
  using ::mpact::sim::util::MemoryWatcher;
  constexpr uint64_t kWatchedAddr = 0x1000;
  constexpr uint64_t kChunkBaseAddr = 0x100000;
  constexpr size_t kChunkSize = 4 * 1024 * 1024;
  constexpr size_t kMultiChunkSize = kChunkSize + 128;

  ASSERT_EQ(state_->memory(), riscv_top_->memory_watcher());
  ASSERT_TRUE(riscv_top_
                  ->SetDataWatchpoint(kWatchedAddr, sizeof(uint32_t),
                                      AccessType::kLoadStore)
                  .ok());

  int direct_load_hits = 0;
  int direct_store_hits = 0;
  ASSERT_TRUE(riscv_top_->memory_watcher()
                  ->SetLoadWatchCallback(
                      MemoryWatcher::AddressRange(
                          kChunkBaseAddr, kChunkBaseAddr + kMultiChunkSize - 1),
                      [&](uint64_t, int) { ++direct_load_hits; })
                  .ok());
  ASSERT_TRUE(riscv_top_->memory_watcher()
                  ->SetStoreWatchCallback(
                      MemoryWatcher::AddressRange(
                          kChunkBaseAddr, kChunkBaseAddr + kMultiChunkSize - 1),
                      [&](uint64_t, int) { ++direct_store_hits; })
                  .ok());

  // Single-chunk debug WriteMemory/ReadMemory over watched word bypasses
  // watchpoints and leaves halt reason and watchpoint info untouched.
  uint32_t write_word = 0x12345678u;
  uint32_t read_word = 0;
  auto res =
      riscv_top_->WriteMemory(kWatchedAddr, &write_word, sizeof(uint32_t));
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), sizeof(uint32_t));
  res = riscv_top_->ReadMemory(kWatchedAddr, &read_word, sizeof(uint32_t));
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), sizeof(uint32_t));
  EXPECT_EQ(read_word, write_word);

  // Multi-chunk (> 4 MiB) debug WriteMemory/ReadMemory across watched range
  // bypasses MemoryWatcher on every chunk.
  std::vector<uint8_t> src(kMultiChunkSize, 0x5Au);
  src[kChunkSize + 17] = 0xA5u;
  std::vector<uint8_t> dst(kMultiChunkSize, 0);
  res = riscv_top_->WriteMemory(kChunkBaseAddr, src.data(), src.size());
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), kMultiChunkSize);
  res = riscv_top_->ReadMemory(kChunkBaseAddr, dst.data(), dst.size());
  ASSERT_TRUE(res.ok()) << res.status();
  EXPECT_EQ(res.value(), kMultiChunkSize);
  EXPECT_EQ(dst, src);

  // Setting and clearing a software breakpoint at the watched address also
  // bypasses `memory_watcher_` data watchpoints.
  uint32_t nop_insn = 0x00000013u;  // addi x0, x0, 0 (32-bit RV32I nop).
  ASSERT_TRUE(
      riscv_top_->WriteMemory(kWatchedAddr, &nop_insn, sizeof(nop_insn)).ok());
  ASSERT_TRUE(riscv_top_->SetSwBreakpoint(kWatchedAddr).ok());
  ASSERT_TRUE(riscv_top_->ClearSwBreakpoint(kWatchedAddr).ok());
  ASSERT_TRUE(
      riscv_top_->WriteMemory(kWatchedAddr, &write_word, sizeof(write_word))
          .ok());

  EXPECT_EQ(direct_load_hits, 0);
  EXPECT_EQ(direct_store_hits, 0);
  auto halt_reason = riscv_top_->GetLastHaltReason();
  ASSERT_TRUE(halt_reason.ok());
  EXPECT_EQ(halt_reason.value(), *RiscVTop::HaltReason::kNone);
  uint64_t wp_addr = 0xFFFFu;
  AccessType wp_type = AccessType::kLoadStore;
  riscv_top_->GetWatchpointInfo(wp_addr, wp_type);
  EXPECT_EQ(wp_addr, 0u);
  EXPECT_EQ(wp_type, AccessType::kNone);

  // Normal core memory access through state_->memory() still triggers the
  // armed data watchpoint.
  auto* db = state_->db_factory()->Allocate<uint32_t>(1);
  state_->memory()->Load(kWatchedAddr, db, nullptr, nullptr);
  EXPECT_EQ(db->Get<uint32_t>(0), write_word);
  db->DecRef();
  halt_reason = riscv_top_->GetLastHaltReason();
  ASSERT_TRUE(halt_reason.ok());
  EXPECT_EQ(halt_reason.value(), *RiscVTop::HaltReason::kDataWatchPoint);
  riscv_top_->GetWatchpointInfo(wp_addr, wp_type);
  EXPECT_EQ(wp_addr, kWatchedAddr);
  EXPECT_EQ(wp_type, AccessType::kLoadStore);

  // Post-init null memory interface returns FailedPreconditionError cleanly,
  // while preserving zero-length fast path and null-buffer InvalidArgument
  // precedence.
  mpact::sim::util::MemoryInterface* orig_memory = state_->memory();
  state_->set_memory(nullptr);
  EXPECT_EQ(riscv_top_->ReadMemory(kWatchedAddr, &read_word, sizeof(uint32_t))
                .status()
                .code(),
            absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(riscv_top_->WriteMemory(kWatchedAddr, &write_word, sizeof(uint32_t))
                .status()
                .code(),
            absl::StatusCode::kFailedPrecondition);
  auto zero_read = riscv_top_->ReadMemory(kWatchedAddr, &read_word, 0);
  ASSERT_TRUE(zero_read.ok()) << zero_read.status();
  EXPECT_EQ(zero_read.value(), 0u);
  auto zero_write = riscv_top_->WriteMemory(kWatchedAddr, &write_word, 0);
  ASSERT_TRUE(zero_write.ok()) << zero_write.status();
  EXPECT_EQ(zero_write.value(), 0u);
  EXPECT_EQ(riscv_top_->ReadMemory(kWatchedAddr, nullptr, sizeof(uint32_t))
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(riscv_top_->WriteMemory(kWatchedAddr, nullptr, sizeof(uint32_t))
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
  state_->set_memory(orig_memory);

  // Pre-init null backing memory (state_->memory() == memory_watcher_ with
  // raw_memory_ == nullptr) also returns FailedPreconditionError via the
  // unwrap branch instead of crashing inside MemoryWatcher.
  RiscVState null_state("RV32Null", RiscVXlen::RV32, nullptr);
  RiscV32Decoder null_decoder(&null_state, nullptr);
  RiscVTop null_top("RiscV32Null", &null_state, &null_decoder);
  ASSERT_EQ(null_state.memory(), null_top.memory_watcher());
  EXPECT_EQ(null_top.ReadMemory(kWatchedAddr, &read_word, sizeof(uint32_t))
                .status()
                .code(),
            absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(null_top.WriteMemory(kWatchedAddr, &write_word, sizeof(uint32_t))
                .status()
                .code(),
            absl::StatusCode::kFailedPrecondition);
  auto null_zero_read = null_top.ReadMemory(kWatchedAddr, &read_word, 0);
  ASSERT_TRUE(null_zero_read.ok()) << null_zero_read.status();
  EXPECT_EQ(null_zero_read.value(), 0u);
  EXPECT_EQ(null_top.ReadMemory(kWatchedAddr, nullptr, sizeof(uint32_t))
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
}

// Verify ClampMemoryAccessLength directly across full 64-bit address spaces
// (where max_address - address + 1 would wrap to 0 when max_address ==
// UINT64_MAX and address == 0), zero lengths, and out-of-bounds addresses.
TEST(ClampMemoryAccessLengthTest, Full64BitRangeWithoutWraparound) {
  using ::mpact::sim::riscv::internal::ClampMemoryAccessLength;
  constexpr uint64_t kU64Max = std::numeric_limits<uint64_t>::max();
  constexpr size_t kSizeMax = std::numeric_limits<size_t>::max();

  // Full 64-bit space: address 0, max_address == UINT64_MAX.
  EXPECT_EQ(ClampMemoryAccessLength(0, kU64Max, 4), 4);
  EXPECT_EQ(ClampMemoryAccessLength(0, kU64Max, kSizeMax), kSizeMax);

  // Upper boundary of UINT64_MAX.
  EXPECT_EQ(ClampMemoryAccessLength(kU64Max, kU64Max, 10), 1);
  EXPECT_EQ(ClampMemoryAccessLength(kU64Max - 3, kU64Max, 10), 4);
  EXPECT_EQ(ClampMemoryAccessLength(kU64Max - 3, kU64Max, 4), 4);
  EXPECT_EQ(ClampMemoryAccessLength(kU64Max - 3, kU64Max, 3), 3);

  // Zero-length inputs must not underflow length - 1.
  EXPECT_EQ(ClampMemoryAccessLength(0, 0x1000, 0), 0);
  EXPECT_EQ(ClampMemoryAccessLength(0, kU64Max - 1, 0), 0);
  EXPECT_EQ(ClampMemoryAccessLength(0, kU64Max, 0), 0);

  // Out-of-bounds addresses return 0 without underflowing max_address -
  // address.
  EXPECT_EQ(ClampMemoryAccessLength(0x1001, 0x1000, 4), 0);
  EXPECT_EQ(ClampMemoryAccessLength(0x1001, 0x1000, 0), 0);
}

// This test will verify that the 64 bit version executes a program properly.
// No need to test other aspects of the top.
TEST_F(RiscVTopTest, RiscV64) {
  delete riscv_top_;
  delete loader_;
  delete decoder_;
  delete state_;

  // New top with 64 bit registers.
  state_ = new RiscVState("RV64", RiscVXlen::RV64, memory_);
  state_->set_rv_fp(fp_state_);
  decoder_ = new RiscV64Decoder(state_, memory_);

  // Make sure the architectural and abi register aliases are added.
  std::string reg_name;
  for (int i = 0; i < 32; i++) {
    reg_name = absl::StrCat(RiscVState::kXregPrefix, i);
    (void)state_->AddRegister<RV64Register>(reg_name);
    (void)state_->AddRegisterAlias<RV64Register>(
        reg_name, ::mpact::sim::riscv::kXRegisterAliases[i]);
  }
  for (int i = 0; i < 32; i++) {
    reg_name = absl::StrCat(RiscVState::kFregPrefix, i);
    (void)state_->AddRegister<RVFpRegister>(reg_name);
    (void)state_->AddRegisterAlias<RVFpRegister>(
        reg_name, ::mpact::sim::riscv::kFRegisterAliases[i]);
  }

  riscv_top_ = new RiscVTop("RV64", state_, decoder_);
  // Set up the elf loader.
  loader_ = new mpact::sim::util::ElfProgramLoader(memory_);

  LoadFile(kArm64FileName);
  ArmSemihostSetup arm_semihost(riscv_top_, memory_);
  // Set breakpoint at printf.
  auto result = loader_->GetSymbol("printf");
  EXPECT_OK(result);
  auto address = result.value().first;
  EXPECT_OK(riscv_top_->SetSwBreakpoint(address));
  EXPECT_OK(riscv_top_->WriteRegister("pc", entry_point_));
  // Initialize stack pointer.
  EXPECT_OK(riscv_top_->WriteRegister("sp", 0x200000));

  // Run to printf.
  testing::internal::CaptureStdout();
  EXPECT_OK(riscv_top_->Run());
  EXPECT_OK(riscv_top_->Wait());

  // Should be stopped at breakpoint, but nothing printed.
  auto halt_result = riscv_top_->GetLastHaltReason();
  CHECK_OK(halt_result);
  EXPECT_EQ(static_cast<int>(halt_result.value()),
            static_cast<int>(HaltReason::kSoftwareBreakpoint));
  EXPECT_EQ(testing::internal::GetCapturedStdout().size(), 0);

  // Run to the end of the program.
  testing::internal::CaptureStdout();
  EXPECT_OK(riscv_top_->Run());
  EXPECT_OK(riscv_top_->Wait());

  // Should be stopped due to semihost halt request. Captured 'Hello World!
  // 5\n'.
  halt_result = riscv_top_->GetLastHaltReason();
  CHECK_OK(halt_result);
  EXPECT_EQ(static_cast<int>(halt_result.value()),
            static_cast<int>(HaltReason::kSemihostHaltRequest));
  EXPECT_EQ("Hello world! 5\n", testing::internal::GetCapturedStdout());

  // Verify that the counter CSRs are non-zero. Mutation testing found the
  // coverage gap.
  EXPECT_NE(riscv_top_->ReadRegister("cycle").value(), 0);
  EXPECT_NE(riscv_top_->ReadRegister("time").value(), 0);
  EXPECT_NE(riscv_top_->ReadRegister("instret").value(), 0);

  // Verify that the hardware perf counters are initialized. These checks are
  // based on coverage gaps found in mutation testing.
  std::vector<int> uninitialized_perf_counter_indices;
  for (int i = 0; i < riscv_top_->counter_hardware_perf()->size(); ++i) {
    if (!riscv_top_->counter_hardware_perf()->at(i).IsInitialized()) {
      uninitialized_perf_counter_indices.push_back(i);
    }
  }
  EXPECT_EQ(uninitialized_perf_counter_indices.size(), 0)
      << "Uninitialized perf counters: "
      << absl::StrJoin(uninitialized_perf_counter_indices, ",");

  // Verify that the hardware perf counters are connected to the CSRs.
  // This is based on a mutation testing finding.
  // Get the CSR value, increment the underlying counter, and verify that the
  // CSR value changes.
  std::vector<std::string> failed_perf_counter_csr_names;
  for (int i = 0; i < riscv_top_->counter_hardware_perf()->size(); ++i) {
    std::string csr_name = absl::StrCat("hpmcounter", i + 3);
    std::string machine_csr_name = absl::StrCat("mhpmcounter", i + 3);
    auto csr_value = riscv_top_->ReadRegister(csr_name).value();
    riscv_top_->counter_hardware_perf()->at(i).Increment(1);
    if (riscv_top_->ReadRegister(csr_name).value() == csr_value) {
      failed_perf_counter_csr_names.push_back(csr_name);
    }
    if (riscv_top_->ReadRegister(machine_csr_name).value() == csr_value) {
      failed_perf_counter_csr_names.push_back(machine_csr_name);
    }
  }
  EXPECT_EQ(failed_perf_counter_csr_names.size(), 0)
      << "Failed CSR names: "
      << absl::StrJoin(failed_perf_counter_csr_names, ",");
}

// Test that executing an illegal instruction does not increment minstret.
TEST_F(RiscVTopTest, IllegalInstructionTrap) {
  uint32_t illegal_instruction = 0;
  EXPECT_OK(
      riscv_top_->WriteMemory(0x1000, &illegal_instruction, sizeof(uint32_t)));
  EXPECT_OK(riscv_top_->WriteRegister("pc", 0x1000));
  EXPECT_OK(riscv_top_->WriteRegister("minstret", 1));

  bool trap_called = false;
  state_->set_on_trap([&trap_called](bool is_interrupt, uint64_t trap_value,
                                     uint64_t exception_code, uint64_t epc,
                                     const Instruction* inst) {
    trap_called = true;
    EXPECT_FALSE(is_interrupt);
    EXPECT_EQ(exception_code,
              *mpact::sim::riscv::ExceptionCode::kIllegalInstruction);
    EXPECT_EQ(epc, 0x1000);
    return false;  // in order to exercise default trap handling
  });

  auto minstret_before = riscv_top_->ReadRegister("minstret");
  EXPECT_OK(minstret_before.status());
  EXPECT_EQ(minstret_before.value(), 0);

  auto res = riscv_top_->Step(1);
  EXPECT_OK(res.status());

  EXPECT_TRUE(trap_called);
  auto minstret_after = riscv_top_->ReadRegister("minstret");
  EXPECT_OK(minstret_after.status());
  EXPECT_EQ(minstret_after.value(), 0);
}

// Test that InvalidateDecodeCache clears cached decoded instructions so the
// decoder is invoked again on subsequent execution.
TEST_F(RiscVTopTest, InvalidateDecodeCacheReDecodesInstruction) {
  constexpr uint64_t kCodeAddr = 0x1000;
  constexpr uint32_t kAddiX1_1 = 0x00100093u;  // addi x1, x0, 1
  constexpr uint32_t kAddiX1_2 = 0x00200093u;  // addi x1, x0, 2

  EXPECT_OK(riscv_top_->WriteMemory(kCodeAddr, &kAddiX1_1, sizeof(kAddiX1_1)));
  EXPECT_OK(riscv_top_->WriteRegister("pc", kCodeAddr));
  EXPECT_OK(riscv_top_->Step(1).status());
  auto x1 = riscv_top_->ReadRegister("x1");
  ASSERT_TRUE(x1.ok());
  EXPECT_EQ(x1.value(), 1u);

  // Overwrite memory without invalidating the decode cache: execution still
  // uses the cached instruction.
  EXPECT_OK(riscv_top_->WriteMemory(kCodeAddr, &kAddiX1_2, sizeof(kAddiX1_2)));
  EXPECT_OK(riscv_top_->WriteRegister("pc", kCodeAddr));
  EXPECT_OK(riscv_top_->Step(1).status());
  x1 = riscv_top_->ReadRegister("x1");
  ASSERT_TRUE(x1.ok());
  EXPECT_EQ(x1.value(), 1u);

  // After invalidating the decode cache, the updated instruction is decoded.
  EXPECT_OK(riscv_top_->InvalidateDecodeCache());
  EXPECT_OK(riscv_top_->WriteRegister("pc", kCodeAddr));
  EXPECT_OK(riscv_top_->Step(1).status());
  x1 = riscv_top_->ReadRegister("x1");
  ASSERT_TRUE(x1.ok());
  EXPECT_EQ(x1.value(), 2u);
}

// Test that InvalidateDecodeCache fails if called while the core is not halted.
TEST_F(RiscVTopTest, InvalidateDecodeCacheFailsWhileExecuting) {
  constexpr uint64_t kCodeAddr = 0x1000;
  constexpr uint32_t kEbreak = 0x00100073u;  // ebreak

  EXPECT_OK(riscv_top_->WriteMemory(kCodeAddr, &kEbreak, sizeof(kEbreak)));
  EXPECT_OK(riscv_top_->WriteRegister("pc", kCodeAddr));

  absl::Status status_during_step = absl::OkStatus();
  bool handler_called = false;
  state_->AddEbreakHandler(
      [this, &status_during_step, &handler_called](const Instruction* inst) {
        handler_called = true;
        status_during_step = riscv_top_->InvalidateDecodeCache();
        riscv_top_->RequestHalt(HaltReason::kUserRequest, inst);
        return true;
      });

  EXPECT_OK(riscv_top_->Step(1).status());
  EXPECT_TRUE(handler_called);
  EXPECT_EQ(status_during_step.code(), absl::StatusCode::kFailedPrecondition);

  // Once halted again, invalidation succeeds.
  EXPECT_OK(riscv_top_->InvalidateDecodeCache());
}

}  // namespace
