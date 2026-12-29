#pragma once

#include <string>

namespace basalt::kernels::cpu {

/// The CPU time this process may use under a cgroup quota, in CPUs (quota / period), or 0 when no group limits it.
/// The tightest quota of the process's group and its ancestors counts: v2 `cpu.max`, v1 `cpu.cfs_quota_us` over
/// `cpu.cfs_period_us`.  A group whose path is not visible under `cgroup_root` (a container's own cgroup namespace)
/// is read at the controller's root, as for the memory limit.  The parameters are for tests; an empty one is the system's
/// own (platform::self_cgroup_path, platform::cgroup_root), and a system with none has no quota.
double cgroup_cpu_quota(const std::string& self_cgroup = "", const std::string& cgroup_root = "");

/// The share of a quota that the threads which compute and the one that waits for them may fill.  Each of them is busy for
/// the whole of a written token, the quota is counted in periods of 100 ms, and the server, the driver's threads and the
/// reader of the files spend from it too.  Measured while a reply was written: threads and caller at 85 % and at 92 % of the
/// quota lost no period; at 96 % they lost 9 of 37, and at 99 % (inferred from the rule, 19.2 CPUs) a reply came at half the speed.
inline constexpr double kQuotaShare = 0.85;

/// `threads`, or as many as fit a quota of `cpu_quota` CPUs (0: none) beside the calling thread: a spent quota throttles the
/// whole group.  They and the caller fill kQuotaShare of it at most.  At least 1.
int threads_in_quota(int threads, double cpu_quota = cgroup_cpu_quota());

}  // namespace basalt::kernels::cpu
