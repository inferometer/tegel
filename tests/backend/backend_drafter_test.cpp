// tests/backend/backend_drafter_test.cpp - D0 T0 drafter capability/arm API and ZHA KV capability refusal (host only).
#include "fake_backend.hpp"

#include "basalt/backend/plan.hpp"
#include "basalt/backend/stages/drafter.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

using namespace basalt::backend;

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}
bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }

DrafterArmDesc make_arm(DrafterKind kind, const char* name, bool available, bool is_default = false) {
    DrafterArmDesc arm;
    arm.kind = kind;
    arm.name = name;
    arm.available = available;
    arm.is_default = is_default;
    arm.caps.supported_kinds = drafter_kind_bit(kind);
    arm.caps.max_window = 8;
    arm.caps.max_draft = 7;
    arm.caps.exact_greedy = true;
    arm.caps.verify_req = drafter_verify_bit(DrafterVerifyReq::TargetWindow) |
                          drafter_verify_bit(DrafterVerifyReq::Rollback);
    return arm;
}

DrafterCaps full_device_caps() {
    DrafterCaps caps;
    caps.supported_kinds = drafter_kind_bit(DrafterKind::Mtp) | drafter_kind_bit(DrafterKind::DFlash2) |
                           drafter_kind_bit(DrafterKind::DMTp) | drafter_kind_bit(DrafterKind::Lookup) |
                           drafter_kind_bit(DrafterKind::UBTree) | drafter_kind_bit(DrafterKind::NextN);
    caps.max_window = 16;
    caps.max_draft = 15;
    caps.tap_layers = (uint64_t{1} << 1) | (uint64_t{1} << 13) | (uint64_t{1} << 25) |
                      (uint64_t{1} << 37) | (uint64_t{1} << 49);
    caps.verify_req = drafter_verify_bit(DrafterVerifyReq::TargetWindow) |
                      drafter_verify_bit(DrafterVerifyReq::TreeMask) |
                      drafter_verify_bit(DrafterVerifyReq::TargetTaps) |
                      drafter_verify_bit(DrafterVerifyReq::Rollback) |
                      drafter_verify_bit(DrafterVerifyReq::RowPositions);
    caps.exact_greedy = true;
    caps.multi_layer = true;
    caps.multi_slot = true;
    caps.tree_verify = true;
    caps.draft_vocab = true;
    caps.deterministic = true;
    return caps;
}

}  // namespace

int run_backend_drafter_test() {
    fails = 0;

    // ---- DrafterKind values/names/roundtrip ----
    {
        check(static_cast<uint8_t>(DrafterKind::Mtp) == 0 && static_cast<uint8_t>(DrafterKind::DFlash2) == 1 &&
                  static_cast<uint8_t>(DrafterKind::DSpark) == 2 &&
                  static_cast<uint8_t>(DrafterKind::Lookup) == 3 &&
                  static_cast<uint8_t>(DrafterKind::Custom) == 4,
              "existing DrafterKind numeric values preserved");
        check(static_cast<uint8_t>(DrafterKind::DMTp) == 5 && static_cast<uint8_t>(DrafterKind::DFly2) == 6 &&
                  static_cast<uint8_t>(DrafterKind::UBTree) == 7 &&
                  static_cast<uint8_t>(DrafterKind::Assistant) == 8 &&
                  static_cast<uint8_t>(DrafterKind::NextN) == 9 &&
                  static_cast<uint8_t>(DrafterKind::Composite) == 10,
              "new DrafterKind arms appended after Custom");

        struct Expected {
            DrafterKind kind;
            const char* name;
        };
        const Expected expected[] = {
            {DrafterKind::Mtp, "mtp"},         {DrafterKind::DFlash2, "dflash2"},
            {DrafterKind::DSpark, "dspark"},   {DrafterKind::Lookup, "lookup"},
            {DrafterKind::Custom, "custom"},   {DrafterKind::DMTp, "dmtp"},
            {DrafterKind::DFly2, "dfly2"},     {DrafterKind::UBTree, "ubtree"},
            {DrafterKind::Assistant, "assistant"}, {DrafterKind::NextN, "nextn"},
            {DrafterKind::Composite, "composite"},
        };
        check(sizeof(expected) / sizeof(expected[0]) == kDrafterKindCount, "expected table covers every kind");
        for (const Expected& e : expected) {
            check(drafter_kind_valid(e.kind), "listed kind valid");
            check(std::strcmp(drafter_kind_name(e.kind), e.name) == 0, "drafter kind name matches");
            const auto parsed = drafter_kind_from_name(e.name);
            check(parsed.has_value() && *parsed == e.kind, "drafter kind name roundtrip");
            check(drafter_kind_bit(e.kind) == (1u << static_cast<uint8_t>(e.kind)), "kind bit one-hot");
            check(!drafter_caps_supports(DrafterCaps{}, e.kind), "default caps support no kinds");
        }
        check(!drafter_kind_valid(static_cast<DrafterKind>(kDrafterKindCount)),
              "out-of-range DrafterKind invalid");
        check(drafter_kind_bit(static_cast<DrafterKind>(kDrafterKindCount)) == 0,
              "out-of-range kind bit is zero");
        check(std::strcmp(drafter_kind_name(static_cast<DrafterKind>(255)), "?") == 0,
              "out-of-range kind name is ?");
        check(!drafter_kind_from_name("MTP") && !drafter_kind_from_name("DFlash2") &&
                  !drafter_kind_from_name("next-n") && !drafter_kind_from_name("") &&
                  !drafter_kind_from_name("unknown"),
              "drafter_kind_from_name rejects unknown/case-mismatched names");
    }

    // ---- DrafterCaps helpers ----
    {
        DrafterCaps caps;
        check(!caps.exact_greedy && !caps.exact_sampled && !caps.multi_layer && !caps.multi_slot &&
                  !caps.tree_verify && !caps.draft_vocab && !caps.host_only && !caps.deterministic &&
                  caps.max_window == 0 && caps.max_draft == 0 && caps.tap_layers == 0 && caps.verify_req == 0 &&
                  caps.supported_kinds == 0,
              "default DrafterCaps advertises nothing");
        caps.supported_kinds = drafter_kind_bit(DrafterKind::DFlash2);
        check(drafter_caps_supports(caps, DrafterKind::DFlash2) &&
                  !drafter_caps_supports(caps, DrafterKind::Mtp) &&
                  !drafter_caps_supports(caps, DrafterKind::UBTree),
              "drafter_caps_supports uses supported_kinds bits");
        caps.tap_layers = (uint64_t{1} << 0) | (uint64_t{1} << 63);
        check(drafter_caps_has_tap(caps, 0) && drafter_caps_has_tap(caps, 63) &&
                  !drafter_caps_has_tap(caps, 1) && !drafter_caps_has_tap(caps, -1) &&
                  !drafter_caps_has_tap(caps, 64),
              "tap layer bit helpers cover 0..63 and reject out-of-range");
        check(drafter_verify_has(drafter_verify_bit(DrafterVerifyReq::TreeMask), DrafterVerifyReq::TreeMask) &&
                  !drafter_verify_has(drafter_verify_bit(DrafterVerifyReq::TreeMask),
                                      DrafterVerifyReq::TargetTaps) &&
                  drafter_verify_bit(DrafterVerifyReq::None) == 0,
              "verify requirement bit helpers");
    }

    // ---- DrafterArmDesc check and selection ----
    {
        const DrafterCaps device = full_device_caps();
        DrafterArmDesc mtp = make_arm(DrafterKind::Mtp, nullptr, true, true);
        check(std::strcmp(drafter_arm_name(mtp), "mtp") == 0, "null arm name falls back to kind name");
        DrafterArmDesc dflash2 = make_arm(DrafterKind::DFlash2, "dflash2", true);
        dflash2.pack_section = "dflash2";
        dflash2.caps.max_window = 16;
        dflash2.caps.max_draft = 15;
        dflash2.caps.multi_layer = true;
        dflash2.caps.multi_slot = true;
        dflash2.caps.draft_vocab = true;
        dflash2.caps.tap_layers = device.tap_layers;
        dflash2.caps.verify_req = drafter_verify_bit(DrafterVerifyReq::TargetWindow) |
                                  drafter_verify_bit(DrafterVerifyReq::TargetTaps) |
                                  drafter_verify_bit(DrafterVerifyReq::Rollback) |
                                  drafter_verify_bit(DrafterVerifyReq::RowPositions);
        DrafterArmDesc dmtp = make_arm(DrafterKind::DMTp, "dmtp", true);
        dmtp.caps.max_window = 15;
        dmtp.caps.max_draft = 14;
        dmtp.caps.multi_layer = true;
        dmtp.caps.verify_req = device.verify_req;
        dmtp.caps.tap_layers = (uint64_t{1} << 1) | (uint64_t{1} << 13) | (uint64_t{1} << 25);
        DrafterArmDesc lookup = make_arm(DrafterKind::Lookup, "lookup", true);
        lookup.caps.host_only = true;
        lookup.caps.max_window = 4;
        lookup.caps.max_draft = 3;
        lookup.caps.verify_req = drafter_verify_bit(DrafterVerifyReq::TargetWindow);
        DrafterArmDesc ubtree = make_arm(DrafterKind::UBTree, "ubtree", true);
        ubtree.caps.exact_greedy = false;
        ubtree.caps.tree_verify = true;
        ubtree.caps.max_window = 16;
        ubtree.caps.max_draft = 15;
        ubtree.caps.verify_req = drafter_verify_bit(DrafterVerifyReq::TargetWindow) |
                                 drafter_verify_bit(DrafterVerifyReq::TreeMask);
        DrafterArmDesc nextn = make_arm(DrafterKind::NextN, "nextn", true);
        nextn.caps.exact_greedy = false;

        DrafterSelectPolicy strict;
        check(drafter_arm_check(device, mtp, strict).ok(), "simple MTP arm satisfies full caps");
        check(drafter_arm_check(device, dflash2, strict).ok(), "multi-layer tapped DFlash2 arm satisfies caps");
        check(drafter_arm_check(device, dmtp, strict).ok(), "DMTp arm satisfies caps");
        check(drafter_arm_check(device, lookup, strict).ok(), "host-only lookup arm satisfies caps");

        // Direct capability rejections with actionable reasons.
        {
            DrafterCaps no_kind = device;
            no_kind.supported_kinds &= ~drafter_kind_bit(DrafterKind::Mtp);
            Result r = drafter_arm_check(no_kind, mtp, strict);
            check(r.status == Status::Refused && contains(r.message, "not supported"),
                  "arm refused when backend lacks kind");
        }
        {
            DrafterArmDesc bad = mtp;
            bad.caps.supported_kinds = 0;
            Result r = drafter_arm_check(device, bad, strict);
            check(r.status == Status::Refused && contains(r.message, "own kind"),
                  "arm refused when descriptor does not include its own kind");
        }
        {
            DrafterArmDesc bad = mtp;
            bad.kind = static_cast<DrafterKind>(kDrafterKindCount);
            Result r = drafter_arm_check(device, bad, strict);
            check(r.status == Status::Refused && contains(r.message, "own kind"),
                  "invalid kind arm refused");
        }
        {
            DrafterArmDesc bad = mtp;
            bad.caps.max_window = 0;
            Result r = drafter_arm_check(device, bad, strict);
            check(r.status == Status::Refused && contains(r.message, "no draft window"),
                  "zero window arm refused");
        }
        {
            DrafterArmDesc bad = mtp;
            bad.caps.max_window = 17;
            Result r = drafter_arm_check(device, bad, strict);
            check(r.status == Status::Refused && contains(r.message, "exceeds backend max window"),
                  "oversized window arm refused");
        }
        {
            DrafterArmDesc bad = mtp;
            bad.caps.max_draft = 16;
            Result r = drafter_arm_check(device, bad, strict);
            check(r.status == Status::Refused && contains(r.message, "exceeds backend max draft"),
                  "oversized draft count refused");
        }
        {
            DrafterCaps no_taps = device;
            no_taps.tap_layers &= ~(uint64_t{1} << 13);
            Result r = drafter_arm_check(no_taps, dflash2, strict);
            check(r.status == Status::Refused && contains(r.message, "target taps"),
                  "missing target tap layers refused");
        }
        {
            DrafterCaps no_verify = device;
            no_verify.verify_req &= ~drafter_verify_bit(DrafterVerifyReq::TargetTaps);
            Result r = drafter_arm_check(no_verify, dflash2, strict);
            check(r.status == Status::Refused && contains(r.message, "verification features"),
                  "missing verify requirement feature refused");
        }
        {
            DrafterCaps no_tree = device;
            no_tree.tree_verify = false;
            Result r = drafter_arm_check(no_tree, ubtree, DrafterSelectPolicy{true, false});
            check(r.status == Status::Refused && contains(r.message, "tree verify"),
                  "tree verify requirement refused without backend tree support");
        }
        {
            DrafterCaps no_slot = device;
            no_slot.multi_slot = false;
            Result r = drafter_arm_check(no_slot, dflash2, strict);
            check(r.status == Status::Refused && contains(r.message, "multi-slot"),
                  "arm requiring multi-slot refused when backend lacks it");
            DrafterSelectPolicy need_slot;
            need_slot.require_multi_slot = true;
            r = drafter_arm_check(device, mtp, need_slot);
            check(r.status == Status::Refused && contains(r.message, "multi-slot"),
                  "policy requiring multi-slot refuses single-slot arm");
            r = drafter_arm_check(device, dflash2, need_slot);
            check(r.ok(), "policy requiring multi-slot accepts multi-slot arm");
        }
        {
            DrafterCaps no_vocab = device;
            no_vocab.draft_vocab = false;
            Result r = drafter_arm_check(no_vocab, dflash2, strict);
            check(r.status == Status::Refused && contains(r.message, "draft-vocabulary"),
                  "draft-vocab requirement refused when backend lacks it");
        }

        // Lossy arms refused unless policy opts in.
        {
            Result r = drafter_arm_check(device, ubtree, strict);
            check(r.status == Status::Refused && contains(r.message, "lossy") &&
                      contains(r.message, "allow_lossy"),
                  "lossy UBTree arm refused by default");
            DrafterSelectPolicy lossy_ok;
            lossy_ok.allow_lossy = true;
            check(drafter_arm_check(device, ubtree, lossy_ok).ok(), "UBTree allowed with allow_lossy");
            check(drafter_arm_check(device, nextn, lossy_ok).ok(), "NextN allowed with allow_lossy");
            r = drafter_arm_check(device, nextn, strict);
            check(r.status == Status::Refused && contains(r.message, "lossy"),
                  "lossy NextN arm refused by default");
        }

        // Explicit request: name, kind alias, unavailable, unsupported, unknown.
        DrafterArmDesc unavailable = make_arm(DrafterKind::DFlash2, "dflash2-off", false);
        unavailable.caps.max_window = 16;
        unavailable.caps.max_draft = 15;
        unavailable.caps.verify_req = device.verify_req;
        const DrafterArmDesc arms[] = {dflash2, mtp, dmtp, lookup, ubtree, nextn, unavailable};
        DrafterSelection sel;
        Result r = drafter_select_arm(device, arms, "dflash2", strict, sel);
        check(r.ok() && sel.arm == &arms[0] && sel.kind == DrafterKind::DFlash2 && !sel.lossy,
              "explicit selection by arm name");
        r = drafter_select_arm(device, arms, "mtp", strict, sel);
        check(r.ok() && sel.arm == &arms[1] && sel.kind == DrafterKind::Mtp && !sel.lossy,
              "explicit selection matches kind name fallback");
        r = drafter_select_arm(device, arms, "dmtp", strict, sel);
        check(r.ok() && sel.arm == &arms[2] && sel.kind == DrafterKind::DMTp, "explicit selection of DMTp");
        r = drafter_select_arm(device, arms, "lookup", strict, sel);
        check(r.ok() && sel.arm == &arms[3] && sel.arm->caps.host_only, "explicit selection of host lookup");
        r = drafter_select_arm(device, arms, "ubtree", strict, sel);
        check(r.status == Status::Refused && sel.arm == nullptr && sel.kind == DrafterKind::Custom &&
                  contains(r.message, "lossy"),
              "explicit lossy arm refused and selection cleared");
        DrafterSelectPolicy lossy_ok;
        lossy_ok.allow_lossy = true;
        r = drafter_select_arm(device, arms, "ubtree", lossy_ok, sel);
        check(r.ok() && sel.arm == &arms[4] && sel.lossy, "explicit lossy arm selected when allowed");
        r = drafter_select_arm(device, arms, "dflash2-off", lossy_ok, sel);
        check(r.status == Status::Refused && sel.arm == nullptr &&
                  contains(r.message, "not available"),
              "explicit unavailable arm refused");
        r = drafter_select_arm(device, arms, "assistant", strict, sel);
        check(r.status == Status::Refused && sel.arm == nullptr &&
                  contains(r.message, "not offered"),
              "explicit arm not in pack refused");
        r = drafter_select_arm(device, arms, "bogus", strict, sel);
        check(r.status == Status::Refused && sel.arm == nullptr &&
                  contains(r.message, "not offered"),
              "unknown requested arm refused");

        // Auto selection: default arm wins, then list order; ineligible default skipped with reason.
        r = drafter_select_arm(device, arms, "", strict, sel);
        check(r.ok() && sel.arm == &arms[1] && sel.kind == DrafterKind::Mtp && !sel.lossy,
              "auto selection prefers available default arm");
        {
            DrafterArmDesc mtp_nodefault = make_arm(DrafterKind::Mtp, "mtp", true, false);
            const DrafterArmDesc no_default[] = {ubtree, dflash2, mtp_nodefault};
            r = drafter_select_arm(device, no_default, "", strict, sel);
            check(r.ok() && sel.arm == &no_default[1] && sel.kind == DrafterKind::DFlash2,
                  "auto selection skips lossy arm and picks first eligible");
        }
        {
            DrafterArmDesc bad_default = mtp;
            bad_default.is_default = true;
            bad_default.caps.max_window = 32;  // exceeds backend max
            const DrafterArmDesc auto_arms[] = {bad_default, dflash2};
            r = drafter_select_arm(device, auto_arms, "", strict, sel);
            check(r.ok() && sel.arm == &auto_arms[1] && sel.kind == DrafterKind::DFlash2,
                  "auto selection falls through ineligible default");
            const DrafterArmDesc only_bad[] = {bad_default};
            r = drafter_select_arm(device, only_bad, "", strict, sel);
            check(r.status == Status::Refused && sel.arm == nullptr &&
                      contains(r.message, "exceeds backend max window"),
                  "auto refusal reports ineligible arm reason");
        }
        {
            const DrafterArmDesc avail_only_lossy[] = {ubtree, nextn};
            r = drafter_select_arm(device, avail_only_lossy, "", strict, sel);
            check(r.status == Status::Refused && contains(r.message, "lossy"),
                  "auto refuses when only lossy arms offered under strict policy");
            r = drafter_select_arm(device, avail_only_lossy, "", lossy_ok, sel);
            check(r.ok() && sel.arm == &avail_only_lossy[0] && sel.lossy,
                  "auto selects lossy arm in list order when allowed");
        }
        {
            const DrafterArmDesc none_avail[] = {unavailable};
            r = drafter_select_arm(device, none_avail, "", strict, sel);
            check(r.status == Status::Refused && sel.arm == nullptr,
                  "auto refuses when no arm is available");
            r = drafter_select_arm(device, std::span<const DrafterArmDesc>(), "", strict, sel);
            check(r.status == Status::Refused && contains(r.message, "no drafter arms"),
                  "auto refuses empty arm list");
        }
    }

    // ---- device caps queries and legacy/default refusal ----
    {
        using namespace basalt::backend::test;
        reset_fake_counters();
        OpTable empty;
        check(!empty.drafter.info.available && empty.drafter.plan == nullptr && empty.drafter.step == nullptr &&
                  empty.drafter.batch_step == nullptr && empty.drafter.commit == nullptr &&
                  empty.drafter.caps == nullptr,
              "default OpTable drafter unavailable with all callbacks null");

        FakeBackend fb;
        init_fake_backend(fb, "fake-legacy", 6, 1);
        // Fake stub keeps legacy step/commit callbacks for existing plan tests, but advertises no drafter caps
        // unless explicitly configured.
        check(fb.ops.drafter.caps == nullptr, "fake backend leaves optional drafter caps callback null by default");
        std::unique_ptr<Device> device;
        check(make_fake_device(fb, fake_caps("GTX 1080", 6, 1), device).ok(), "fake legacy device open");
        const DrafterCaps no_caps = device_drafter_caps(*device);
        check(no_caps.supported_kinds == 0 && no_caps.max_window == 0 && !no_caps.exact_greedy,
              "device_drafter_caps returns empty caps without caps callback");
        const KvFormatCaps kv_default = device_kv_format_caps(*device);
        check(kv_default.supports(KvFormat::F16) && kv_default.supports(KvFormat::INT8) &&
                  !kv_default.supports(KvFormat::Zha) && !kv_default.supports(KvFormat::FP8),
              "device_kv_format_caps reflects fake default (no Zha)");
        check(!device_supports_kv(*device, KvFormat::Zha), "device_supports_kv refuses Zha by default");

        // Explicit capability callbacks advertise Zha/drafter caps only when configured.
        fb.ops.codec.supports_kv = [](Device&, KvFormat fmt) {
            return fmt == KvFormat::F16 || fmt == KvFormat::Zha;
        };
        check(device_supports_kv(*device, KvFormat::Zha),
              "explicit backend hook can advertise Zha");
        const KvFormatCaps kv_zha = device_kv_format_caps(*device);
        check(kv_zha.supports(KvFormat::Zha) && kv_zha.supports(KvFormat::F16) &&
                  !kv_zha.supports(KvFormat::INT8),
              "device_kv_format_caps picks up explicit Zha advertisement");
        fb.ops.codec.info.available = false;
        const KvFormatCaps kv_absent = device_kv_format_caps(*device);
        check(!kv_absent.any() && !device_supports_kv(*device, KvFormat::Zha),
              "unavailable codec advertises no KV formats including Zha");
        fb.ops.codec.info.available = true;

        fb.ops.drafter.caps = [](Device&) {
            DrafterCaps c = full_device_caps();
            c.supported_kinds |= 0x80000000u;  // invalid high bit must be masked by query
            return c;
        };
        const DrafterCaps queried = device_drafter_caps(*device);
        check(drafter_caps_supports(queried, DrafterKind::Mtp) &&
                  drafter_caps_supports(queried, DrafterKind::UBTree) &&
                  (queried.supported_kinds & 0x80000000u) == 0 && queried.max_window == 16 &&
                  drafter_caps_has_tap(queried, 13) && queried.deterministic,
              "device_drafter_caps queries callback and masks invalid kind bits");
        fb.ops.drafter.info.available = false;
        const DrafterCaps unavailable_stage = device_drafter_caps(*device);
        check(unavailable_stage.supported_kinds == 0 && unavailable_stage.max_window == 0,
              "unavailable drafter stage yields empty caps even with callback set");
    }

    return fails ? 1 : 0;
}

int main() { return run_backend_drafter_test(); }
