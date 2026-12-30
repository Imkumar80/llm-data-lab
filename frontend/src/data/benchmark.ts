// Average of three training seeds, copied from docs/assets/tool_sim_dev/{scores,differences}.csv
export type Arm = { id: string; label: string; pct: number; lo: number; hi: number; accent: boolean };
export type Diff = { label: string; points: number; lo: number; hi: number };

export const ARMS: Arm[] = [
  { id: "base", label: "Base model", pct: 49.0, lo: 42.0, hi: 56.0, accent: false },
  { id: "raw", label: "Raw", pct: 49.3, lo: 42.7, hi: 56.0, accent: false },
  { id: "raw_part", label: "Raw, random part", pct: 54.5, lo: 48.0, hi: 61.0, accent: false },
  { id: "passes", label: "Passes only", pct: 66.5, lo: 60.0, hi: 72.8, accent: false },
  { id: "passes_part", label: "Passes, random part", pct: 65.2, lo: 58.8, hi: 71.5, accent: false },
  { id: "curated", label: "Curated", pct: 65.7, lo: 59.2, hi: 72.2, accent: true },
  { id: "curated_long", label: "Curated, longer", pct: 66.0, lo: 59.7, hi: 72.3, accent: false },
  { id: "curated_dpo", label: "Curated, then DPO", pct: 67.0, lo: 60.7, hi: 73.3, accent: false },
];

export const DIFFS: Diff[] = [
  { label: "Curated vs raw", points: 16.3, lo: 11.3, hi: 21.7 },
  { label: "Curated vs raw, random part", points: 11.2, lo: 6.8, hi: 15.8 },
  { label: "Curated vs passes, random part", points: 0.5, lo: -1.2, hi: 2.5 },
  { label: "Curated, longer vs passes only", points: -0.5, lo: -2.0, hi: 1.0 },
];
