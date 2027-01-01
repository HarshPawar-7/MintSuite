/* VoiceMint shim: Rust std weakly references pidfd_spawnp/pidfd_getpid
 * (glibc 2.39). Defining them here keeps libtinyasr.so loadable on
 * older glibc (Linux Mint 21 = 2.35). TinyASR never spawns processes;
 * these exist only so the dynamic loader does not demand GLIBC_2.39. */
#include <errno.h>
#include <stddef.h>
int pidfd_spawnp(int *pidfd, const char *path, const void *file_actions,
                 const void *attrp, char *const argv[], char *const envp[]) {
    (void)pidfd; (void)path; (void)file_actions; (void)attrp;
    (void)argv; (void)envp;
    errno = ENOSYS;
    return ENOSYS;
}
int pidfd_getpid(int pidfd) {
    (void)pidfd;
    errno = ENOSYS;
    return -1;
}
