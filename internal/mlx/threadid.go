package mlx

/*
#include <pthread.h>
#include <stdint.h>
static uint64_t machus_thread_id(void) {
    uint64_t tid = 0;
    pthread_threadid_np(NULL, &tid);
    return tid;
}
*/
import "C"

// osThreadID returns the current OS thread's ID (macOS). Used by tests that need
// to prove two goroutines really ran on different threads.
func osThreadID() uint64 { return uint64(C.machus_thread_id()) }
