// set_policy — privileged control-plane tool for RDNA4 container virtualization.
//
// Issues AMDKFD_IOC_SET_TENANT_POLICY to pin a target tenant PID's GPU limits
// in the (patched) KFD driver. The tenant cannot relax these via its own
// set_vram_cap / set_cu_mask / queue-priority calls — enforcement is in-kernel.
//
// Needs CAP_SYS_ADMIN (run as root or via a privileged control container).
//
//   build:  make            (or: cc -O2 -o set_policy set_policy.c)
//   usage:  sudo ./set_policy --pid <PID> [--gpu <gpu_id>] \
//                  [--vram-mb <MB>] [--cu <first-last>] [--prio-max <0..15>] [--lock]
//
//   examples:
//     # cap tenant 4242 to 512 MB VRAM and the first half of the CUs (0..31):
//     sudo ./set_policy --pid 4242 --vram-mb 512 --cu 0-31 --lock
//     # priority ceiling only:
//     sudo ./set_policy --pid 4242 --prio-max 2
//
// gpu_id: see /sys/class/kfd/kfd/topology/nodes/*/gpu_id (default: first non-CPU node).
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/ioctl.h>
#include <linux/ioctl.h>

// ── KFD ABI (mirrors the patched include/uapi/linux/kfd_ioctl.h) ──
struct kfd_ioctl_set_tenant_policy_args {
    uint64_t cu_mask_ptr;     // ptr to u32[] allowed-CU bitmap; 0 = no CU policy
    uint64_t vram_cap_bytes;  // VRAM hard cap; 0 = no VRAM policy
    uint32_t target_pid;      // tenant host PID (init ns)
    uint32_t gpu_id;          // KFD gpu_id
    uint32_t num_cu_mask;     // CU bitmap bit count (multiple of 32); 0 = no CU policy
    uint8_t  prio_max;        // max queue priority; 0xFF = no priority policy
    uint8_t  lock;            // 1 = clamp tenant self-config to policy
    uint16_t pad;
};
#define AMDKFD_IOC_SET_TENANT_POLICY \
    _IOWR('K', 0x29, struct kfd_ioctl_set_tenant_policy_args)

// auto-detect the first GPU (non-CPU) KFD node's gpu_id
static uint32_t detect_gpu_id(void) {
    const char *base = "/sys/class/kfd/kfd/topology/nodes";
    DIR *d = opendir(base);
    if (!d) return 0;
    uint32_t best = 0; struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
        char p[512]; snprintf(p, sizeof p, "%s/%s/gpu_id", base, e->d_name);
        FILE *f = fopen(p, "r"); if (!f) continue;
        uint32_t id = 0; if (fscanf(f, "%u", &id) == 1 && id != 0 && best == 0) best = id;
        fclose(f);
    }
    closedir(d);
    return best;
}

static void usage(const char *a0) {
    fprintf(stderr,
      "usage: %s --pid <PID> [--gpu <gpu_id>] [--vram-mb <MB>] "
      "[--cu <first-last>] [--prio-max <0..15>] [--lock]\n", a0);
}

int main(int argc, char **argv) {
    struct kfd_ioctl_set_tenant_policy_args a; memset(&a, 0, sizeof a);
    a.prio_max = 0xFF;                       // sentinel: no priority policy
    int cu_first = -1, cu_last = -1;
    uint32_t cu_words = 0; uint32_t cu_mask[8] = {0};   // up to 256 CUs

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--pid") && i+1 < argc) a.target_pid = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gpu") && i+1 < argc) a.gpu_id = strtoul(argv[++i], 0, 0);
        else if (!strcmp(argv[i], "--vram-mb") && i+1 < argc) a.vram_cap_bytes = (uint64_t)atoll(argv[++i]) << 20;
        else if (!strcmp(argv[i], "--prio-max") && i+1 < argc) a.prio_max = (uint8_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lock")) a.lock = 1;
        else if (!strcmp(argv[i], "--cu") && i+1 < argc) {
            if (sscanf(argv[++i], "%d-%d", &cu_first, &cu_last) != 2) { usage(argv[0]); return 2; }
        } else { usage(argv[0]); return 2; }
    }
    if (a.target_pid == 0) { usage(argv[0]); return 2; }
    if (a.gpu_id == 0) a.gpu_id = detect_gpu_id();
    if (a.gpu_id == 0) { fprintf(stderr, "could not detect a GPU gpu_id; pass --gpu\n"); return 1; }

    // build the CU allow-bitmap if --cu given (round bit count up to 32)
    if (cu_first >= 0) {
        if (cu_last < cu_first || cu_last >= 256) { fprintf(stderr, "bad --cu range\n"); return 2; }
        for (int c = cu_first; c <= cu_last; c++) cu_mask[c >> 5] |= (1u << (c & 31));
        cu_words = (cu_last >> 5) + 1;
        a.cu_mask_ptr = (uint64_t)(uintptr_t)cu_mask;
        a.num_cu_mask = cu_words * 32;
    }

    int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (fd < 0) { perror("open /dev/kfd"); return 1; }
    if (ioctl(fd, AMDKFD_IOC_SET_TENANT_POLICY, &a) != 0) {
        perror("SET_TENANT_POLICY (need CAP_SYS_ADMIN + patched amdgpu?)"); close(fd); return 1;
    }
    close(fd);

    printf("policy applied: pid=%u gpu_id=%u", a.target_pid, a.gpu_id);
    if (a.vram_cap_bytes) printf(" vram_cap=%lluMB", (unsigned long long)(a.vram_cap_bytes >> 20));
    if (cu_words) printf(" cu=%d-%d (%u CUs)", cu_first, cu_last, cu_last - cu_first + 1);
    if (a.prio_max != 0xFF) printf(" prio_max=%u", a.prio_max);
    printf(" lock=%u\n", a.lock);
    return 0;
}
