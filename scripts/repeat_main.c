/*
 * Profiling driver (checkpoint 1.3), not part of the kNN program.
 *
 * Runs the whole program KNN_REPEAT times in one process, so that the loop
 * times Intel Advisor gets by sampling (one sample every 10 ms) rest on enough
 * samples: the fast versions run the distance loop for only 12-50 ms.
 *
 * Before the first pass it also removes the disturbances found:
 *  - Output. Advisor and VTune start the program with a Windows console as its
 *    stdout, where each per-instance printf ("class id:") takes about 20 us
 *    instead of 0.1 us. For WISDM that is more time than the distance loop
 *    itself. The driver sends stdout to KNN_OUTPUT (a file), as in a normal
 *    redirected run.
 *  - Migration between P- and E-cores. If the environment variable KNN_PIN_CPU
 *    is set, the main thread (only) is pinned to that logical CPU. The
 *    profiler's own thread in this process stays free to run elsewhere; pinning
 *    the whole process makes both share one CPU and the samples are wrong.
 *  - Stack position. This driver's own stack frame moves the program's frame.
 *    In one build (PAMAP2, double, blocked, -Ofast -march=native -flto) that
 *    put a 32-byte spill of the distance loop across a 4 KB page and made it
 *    9 times slower. run_passes() is therefore called with a padding that gives
 *    knn_main the same offset within a page as main has in a normal run.
 *
 * Built only by scripts/common.py build(..., repeat=R), which compiles the
 * unchanged knn sources with -Dmain=knn_main (renaming main() in main.c) and
 * -DKNN_REPEAT=R. Each pass re-reads the data files and classifies the test
 * set one instance at a time, exactly as a normal run does.
 */
#undef main

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
#endif

#ifndef KNN_REPEAT
#define KNN_REPEAT 1
#endif
#ifndef KNN_OUTPUT
#define KNN_OUTPUT "program_output_raw.txt" // in the working directory
#endif

int knn_main();

#define PAGE 4096
// baseline x86-64: with AVX gcc realigns the stack frames, which breaks the arithmetic below
#define PLAIN_FRAME __attribute__((noinline, target("arch=x86-64")))

/* Call knn_main KNN_REPEAT times, with its stack at page offset `entry`.
 * A call pushes 8 bytes (the return address), and alloca of a multiple of 16
 * lowers the stack pointer by exactly that amount. x86-64 only. */
static PLAIN_FRAME int run_passes(uintptr_t entry) {
	uintptr_t sp;
	__asm__ volatile("mov %%rsp, %0" : "=r"(sp));
	size_t pad = (sp - 8 - entry) % PAGE;
	volatile char *block = __builtin_alloca(pad + PAGE); // + PAGE: never empty
	block[0] = 0;

	int status = 0;
	for (int r = 0; r < KNN_REPEAT && status == 0; r++)
		status = knn_main();
	block[0] = 1; // keeps the block alive during the calls
	return status;
}

PLAIN_FRAME int main(void) {
	// append: Advisor's roofline runs the program twice (survey, then trip counts)
	if (freopen(KNN_OUTPUT, "a", stdout) == NULL)
		return 1;

#ifdef _WIN32
	const char *cpu = getenv("KNN_PIN_CPU");
	if (cpu != NULL && SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << atoi(cpu)) == 0)
		return 1;
#endif

	return run_passes((uintptr_t) __builtin_dwarf_cfa() - 8);
}
