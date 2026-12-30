// Copied from docs/large_log_benchmark.md. `prepare` before and after the rewrite: seconds and peak GB of memory.
export const LARGE_LOG = [
  { size: "250 MB", time: [131, 22], memory: [1.9, 1.5] },
  { size: "500 MB", time: [263, 41], memory: [3.0, 1.6] },
  { size: "1 GB", time: [604, 81], memory: [4.5, 1.8] },
  { size: "5 GB", time: [2677, 398], memory: [18.7, 2.9] },
];
