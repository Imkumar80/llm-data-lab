// Copied from the table in section 1 of docs/real_logs_report.md.
// exported: SFT rows. failed: runs labelled as failures, some of them used in DPO pairs. other: broken, cut off, empty, duplicate or server error.
export type Source = { name: string; exported: number; failed: number; other: number; labelled: boolean };

export const SOURCES: Source[] = [
  { name: "SWE-agent", exported: 17, failed: 183, other: 0, labelled: true },
  { name: "SWE-smith", exported: 105, failed: 95, other: 0, labelled: true },
  { name: "OpenHands", exported: 101, failed: 76, other: 23, labelled: true },
  { name: "tau-bench", exported: 91, failed: 106, other: 3, labelled: true },
  { name: "Hermes", exported: 170, failed: 0, other: 30, labelled: false },
  { name: "Toucan", exported: 200, failed: 0, other: 0, labelled: false },
  { name: "Claude Code traces", exported: 25, failed: 0, other: 5, labelled: false },
  { name: "Harbor", exported: 11, failed: 0, other: 1, labelled: false },
];
