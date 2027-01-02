// tests/core/conversation_store_lock_cases.cpp - conversation_store_test cases for the directory and writer locks: a failed queued
// replacement keeping the persisted snapshot, and the directory lock failing closed under an outside holder; a full drive, a return
// to a chat still being written, and files a killed program left.
#include "conversation_store_fixture.hpp"
#include "../../src/core/conversation_store_format.hpp"
#include "../platform/file_limit.hpp"

using namespace basalt::core;

namespace conversation_store_test {
// A queued replacement of a persisted snapshot that fails to write leaves the persisted snapshot alone: put()
// used to remove the previous file at queue time, before the replacement had been written, so any write
// failure after that - a writer-lock timeout included - lost both copies.  The failure here is forced by
// putting a directory where the write's temporary file goes (the same blocker same_name_again uses), and the
// second half holds the writer lock briefly, which a queued write must wait out and then land.
void put_failure_keeps_stored(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids(8192);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3);
    const SavedConversation img = image(ids, {});
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && st.holds(ids, {}, true));
        const std::vector<std::string> names = files_of(dir, 0);
        CHECK(names.size() == 1);
        if (names.empty()) return;
        const std::string path = dir + "/" + names[0];
        uint64_t sz = 0;
        CHECK(basalt::platform::file_size(path, sz) && sz > 0);
        // the replacement cannot be written: its temporary file is a directory
        const std::string blocker = path + "." + std::to_string((long long) basalt::platform::process_id()) + ".tmp";
        CHECK(basalt::platform::make_dirs(blocker));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && basalt::platform::file_size(path, sz) && st.holds(ids, {}, true));
        SavedConversation got;
        const std::vector<int32_t> p = prompt_at(ids, ids.size());
        const auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err) && same_kv(got.kv, img.kv));
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::path(std::u8string(blocker.begin(), blocker.end())), ec);
        // a writer lock held briefly: the queued write waits for it and lands
        basalt::platform::FileLock held;
        CHECK(basalt::platform::lock_file(dir + "/.shared/writer", held));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        basalt::platform::unlock_file(held);
        st.flush();
        CHECK(st.stats().files == 1 && st.holds(ids, {}, true));
    }
    {   // after a restart the snapshot is there as before
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err) && st.stats().files == 1 && st.holds(ids, {}, true));
    }
    remove_dir(dir);
}

// The drive takes no more bytes in the middle of a queued write: the kernel ends each file at `limit` bytes. That chat is
// dropped, with nothing of it left in the folder under a name a later start would read; the copy of it stored before
// still resumes with its own bytes, in this store and in the next; and the store writes again once there is room.
void drive_full_in_a_write(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids;
    const SavedConversation old = shaped(kShapes[5], ids);
    std::vector<int32_t> more = ids;
    more.resize(ids.size() + 5000, 23);
    const SavedConversation longer = image(more, {1000, 2048, 4096, 6000, 9500, more.size()});
    const std::vector<int32_t> prompt = prompt_at(more, more.size());
    const auto old_resumes = [&](Store& st) {
        const auto m = st.best(prompt.data(), prompt.size(), {}, true);
        SavedConversation got;
        CHECK(m.tokens > 0 && m.tokens <= (int64_t) ids.size() && st.load(m, got, err));
        CHECK(std::equal(got.live.ids.begin(), got.live.ids.end(), ids.begin()));
    };
    uint64_t largest = 0;   // of the longer one's files
    {
        Store st;
        CHECK(st.open(dir + "-room", id, 1ull << 30, err) && st.write(source(longer), err));
        for (const auto& [name, bytes] : dir_files(dir + "-room")) largest = std::max<uint64_t>(largest, bytes.size());
        CHECK(largest > 1u << 20);
    }
    remove_dir(dir + "-room");
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err) && st.put(SavedConversation(old), 1ull << 30));
        st.flush();
        for (const uint64_t limit : {uint64_t{0}, uint64_t{4096}, largest / 3, largest / 2 + 1, largest - 1}) {
            const uint64_t dropped = st.stats().dropped;
            {
                const basalt::test::FileSizeLimit full(limit);
                if (!full.set()) return;   // a system without such a limit
                CHECK(st.put(SavedConversation(longer), 1ull << 30));   // the request that hands it over goes on
                st.flush();
            }
            CHECK(st.stats().dropped == dropped + 1 && st.queued_bytes() == 0 && st.enabled());
            CHECK(!st.holds(more, {}, true) && st.stats().files == 1);
            for (const auto& [name, bytes] : dir_files(dir)) CHECK(!name.ends_with(".tmp"));
            old_resumes(st);
            Store next;
            CHECK(next.open(dir, id, 1ull << 30, err) && next.stats().files == 1);
            old_resumes(next);
        }
        CHECK(st.put(SavedConversation(longer), 1ull << 30));
        st.flush();
        const auto m = st.best(prompt.data(), prompt.size(), {}, true);
        SavedConversation got;
        CHECK(m.tokens == (int64_t) more.size() && st.load(m, got, err) && same_kv(got.kv, longer.kv));
    }
    remove_dir(dir);
}

// A chat that comes back while the writer still has it is taken from the writer's image, the same bytes, and the write
// goes on behind it; so does one whose next turn is handed over before the first one is on the drive.
void back_while_it_is_written(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids, others;
    const SavedConversation a = shaped(kShapes[0], ids), b = shaped(kShapes[3], others);
    std::vector<int32_t> more = ids;
    more.resize(ids.size() + 700, 31);
    const SavedConversation longer = image(more, {1000, more.size()});
    const auto resumes = [&](Store& st, const std::vector<int32_t>& of, const SavedConversation& want) {
        const std::vector<int32_t> p = prompt_at(of, of.size());
        const auto m = st.best(p.data(), p.size(), {}, true);
        SavedConversation got;
        return m.tokens == (int64_t) of.size() && st.load(m, got, err) && same_kv(got.kv, want.kv) && got.live.ids == of;
    };
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        basalt::platform::FileLock held;   // the drive that does not get on: a write waits for this lock
        CHECK(basalt::platform::lock_file(dir + "/.shared/writer", held));
        CHECK(st.put(SavedConversation(a), 1ull << 30) && st.put(SavedConversation(b), 1ull << 30));
        std::this_thread::sleep_for(std::chrono::milliseconds(200));   // the writer has taken the first one
        CHECK(st.stats().written == 0 && st.queued_bytes() > 0);
        CHECK(resumes(st, ids, a) && resumes(st, others, b));
        CHECK(st.put(SavedConversation(longer), 1ull << 30) && resumes(st, more, longer));
        CHECK(st.stats().written == 0);
        basalt::platform::unlock_file(held);
        st.flush();
        CHECK(st.queued_bytes() == 0 && resumes(st, more, longer) && resumes(st, others, b));
    }
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err) && resumes(st, more, longer) && resumes(st, others, b));
    }
    remove_dir(dir);
}

// A program that ended in the middle of a write: whatever length its unfinished file has, under the temporary name or
// (a drive that lost its last writes) under the real one, the next start does not take it for a whole chat.
void cut_off_file(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids;
    const SavedConversation a = shaped(kShapes[0], ids);
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err) && st.write(source(a), err));
    }
    const auto whole = dir_files(dir);
    const std::vector<int32_t> p = prompt_at(ids, ids.size());
    for (const auto& [name, bytes] : whole)
        for (const size_t left : {size_t{0}, size_t{4096}, bytes.size() / 2, bytes.size() - 1})
            for (const bool named : {false, true}) {
                const std::string path = dir + "/" + name;
                CHECK(basalt::platform::remove_file(path));
                std::FILE* f = basalt::platform::open_file_utf8(named ? path : path + ".7.tmp", "wb");
                CHECK(f != nullptr);
                if (f == nullptr) return;
                CHECK(std::fwrite(bytes.data(), 1, left, f) == left);
                std::fclose(f);
                Store st;
                CHECK(st.open(dir, id, 1ull << 30, err));
                const auto m = st.best(p.data(), p.size(), {}, true);
                SavedConversation got;
                CHECK(m.tokens == 0 || !st.load(m, got, err));   // read again from its first token
                CHECK(st.put(SavedConversation(a), 1ull << 30));   // and stored anew
                st.flush();
                const auto again = st.best(p.data(), p.size(), {}, true);
                CHECK(again.tokens == (int64_t) ids.size() && st.load(again, got, err) && same_kv(got.kv, a.kv));
                basalt::platform::remove_file(path + ".7.tmp");
            }
    remove_dir(dir);
}

namespace {
// A file whose write time is `age` ago, on the clock list_files gives.
void aged_file(const std::string& path, int64_t age_seconds) {
    std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
    CHECK(f != nullptr);
    if (f) { std::fputc(1, f); std::fclose(f); }
    std::error_code ec;
    const std::string utf8 = path;
    std::filesystem::last_write_time(std::filesystem::path(std::u8string(utf8.begin(), utf8.end())),
                                     std::filesystem::file_time_type::clock::now() -
                                         std::chrono::seconds(age_seconds),
                                     ec);
    CHECK(!ec);
}
}  // namespace

// The directory lock is fail-closed: a second open while another holder owns .shared/lock reports failure and
// deletes nothing (a two-hour-old .tmp marker survives), and retrying on the same object after the holder lets
// go opens cleanly.  A lock path that cannot be opened at all (a directory in its place) fails promptly, not
// after a contention wait, and .shared itself must be creatable.  clear() under a held directory lock drops
// nothing.
void dir_lock_fail_closed(const std::string& dir, uint64_t id) {
    std::string err;
    // a permanent error: .shared/lock is a directory, so the lock cannot even be opened
    {
        CHECK(basalt::platform::make_dirs(dir + "/.shared/lock"));
        aged_file(dir + "/marker.tmp", 7200);
        Store st;
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(!st.open(dir, id, 1ull << 30, err));
        const auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0).count();
        CHECK(waited < 2000);   // a permanent error is prompt, not a contention timeout
        uint64_t sz = 0;
        CHECK(basalt::platform::file_size(dir + "/marker.tmp", sz));
        std::error_code ec;
        const std::string shared = dir + "/.shared";
        std::filesystem::remove_all(std::filesystem::path(std::u8string(shared.begin(), shared.end())), ec);
        CHECK(!ec);
        CHECK(st.open(dir, id, 1ull << 30, err));   // the same object retries cleanly
        CHECK(!basalt::platform::file_size(dir + "/marker.tmp", sz));   // and the stale marker is swept now
    }
    remove_dir(dir);
    // .shared that cannot be created: a file in its place
    {
        std::error_code ec;
        const std::string whole = dir;
        std::filesystem::remove_all(std::filesystem::path(std::u8string(whole.begin(), whole.end())), ec);
        CHECK(!ec);
        CHECK(basalt::platform::make_dirs(dir));
        std::FILE* f = basalt::platform::open_file_utf8(dir + "/.shared", "wb");
        CHECK(f != nullptr);
        if (f) std::fclose(f);
        Store st;
        CHECK(!st.open(dir, id, 1ull << 30, err));
        basalt::platform::remove_file(dir + "/.shared");
    }
    remove_dir(dir);
    // contention: an independent holder of .shared/lock
    {
        std::vector<int32_t> ids;
        const SavedConversation x = shaped(kShapes[0], ids);
        {
            Store a;
            CHECK(a.open(dir, id, 1ull << 30, err) && a.write(source(x), err));
        }
        aged_file(dir + "/marker.tmp", 7200);
        basalt::platform::FileLock holder;
        CHECK(basalt::platform::lock_file(dir + "/.shared/lock", holder));
        Store st;
        CHECK(!st.open(dir, id, 1ull << 30, err));   // bounded wait, then failure - not a success unlocked
        CHECK(!st.enabled());
        uint64_t sz = 0;
        CHECK(basalt::platform::file_size(dir + "/marker.tmp", sz));   // the marker survives
        basalt::platform::unlock_file(holder);
        CHECK(st.open(dir, id, 1ull << 30, err));   // retry on the same object
        CHECK(st.stats().files == 1 && !basalt::platform::file_size(dir + "/marker.tmp", sz));
        const std::vector<int32_t> p = prompt_at(ids, ids.size());
        const auto m = st.best(p.data(), p.size(), {}, true);
        SavedConversation got;
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err) && same_kv(got.kv, x.kv));
        // clear() under a held directory lock drops nothing; after release it drops the conversation
        CHECK(basalt::platform::lock_file(dir + "/.shared/lock", holder));
        CHECK(st.clear().conversations == 0 && st.stats().files == 1);
        basalt::platform::unlock_file(holder);
        CHECK(st.clear().conversations == 1 && st.stats().files == 0);
    }
    remove_dir(dir);
}
// A lock file turned permanently un-lockable after the store opened: the background writer must fail the job
// promptly rather than spin a core (writer lock) or park forever (directory lock), and the stored conversation
// must survive the failed write. Removing the blocker lets the next write land. (giveen's second report.)
void permanent_blockers_after_open(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids(8192);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3);
    const SavedConversation img = image(ids, {});
    const auto stored = [&](Store& st) {
        CHECK(st.stats().files == 1 && st.holds(ids, {}, true));
        SavedConversation got;
        const std::vector<int32_t> p = prompt_at(ids, ids.size());
        const auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == (int64_t) ids.size() && st.load(m, got, err) && same_kv(got.kv, img.kv));
    };
    // the writer lock: .shared/writer replaced by a directory once a job is queued
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        st.flush();
        stored(st);
        CHECK(basalt::platform::remove_file(dir + "/.shared/writer"));
        CHECK(basalt::platform::make_dirs(dir + "/.shared/writer"));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        const auto t0 = std::chrono::steady_clock::now();
        st.flush();   // the job fails at once; a busy-wait or park would hold flush far past the bound below
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        CHECK(ms < 2000);
        stored(st);
        const std::string writer_path = dir + "/.shared/writer";
        const std::u8string writer_u8(writer_path.begin(), writer_path.end());
        std::error_code ec;
        const bool removed = std::filesystem::remove(std::filesystem::path(writer_u8), ec);
        CHECK(removed && !ec);
        CHECK(st.enabled());   // the store stays usable: only the job failed
        // a distinguishable snapshot: a different conversation proves the recovery write actually landed
        SavedConversation fresh = img;
        fresh.live.ids[0] ^= 0x5eed;   // a plain-vector copy: a distinct conversation, same shape
        CHECK(st.put(SavedConversation(fresh), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 2 && st.holds(fresh.live.ids, {}, true));
    }
    remove_dir(dir);
    // the directory lock: .shared/lock unlinked and replaced by a directory after the store opened
    {
        Store st;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        st.flush();
        stored(st);
        CHECK(basalt::platform::remove_file(dir + "/.shared/lock"));
        CHECK(basalt::platform::make_dirs(dir + "/.shared/lock"));
        CHECK(st.put(SavedConversation(img), 1ull << 30));
        const auto t0 = std::chrono::steady_clock::now();
        st.flush();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        CHECK(ms < 2000);
        stored(st);   // the old snapshot is still there, readable
    }
    remove_dir(dir);
}

// Indexing a conversation another process placed leaves the loads' read buffers alone: the writer thread indexes while
// the serving thread may be loading, and a load checks a piece's hash in its buffer before it copies the piece out.
void index_leaves_the_loads_buffers(const std::string& dir, uint64_t id) {
    std::string err;
    std::vector<int32_t> ids(8192), other(8192), mine(4096);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3), other[i] = (int32_t) (i * 5 + 1);
    for (size_t i = 0; i < mine.size(); ++i) mine[i] = (int32_t) (i * 3 + 2);
    {
        Store a, b;
        CHECK(b.open(dir, id, 1ull << 30, err) && b.put(image(ids, {}), 1ull << 30));
        b.flush();
        CHECK(a.open(dir, id, 1ull << 30, err) && a.holds(ids, {}, true));
        CHECK(b.put(image(other, {}), 1ull << 30));
        b.flush();
        CHECK(a.put(image(mine, {}), 1ull << 30));   // its write looks at what the other store placed
        a.flush();
        CHECK(a.holds(other, {}, true));
        CHECK(ConversationStoreFixture::read_buffers(a) == 0);   // no load has run
        const std::vector<int32_t> p = prompt_at(other, other.size());
        SavedConversation got;
        CHECK(a.load(a.best(p.data(), p.size(), {}, true), got, err));
        CHECK(ConversationStoreFixture::read_buffers(a) > 0);
    }
    remove_dir(dir);
}
}  // namespace conversation_store_test
