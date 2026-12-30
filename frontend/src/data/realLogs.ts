// What happened to each record of the eight samples in section 1 of docs/real_logs_report.md, in file order.
// Run lengths: "3e2f" is three exported records, then two failed runs. Totals match the report's table.
// e: SFT row. f: labelled as a failure, some used in DPO pairs. o: broken, cut off, empty, duplicate or server error.
export type Outcome = "e" | "f" | "o";
export type Source = { name: string; labelled: boolean; records: string };

export const SOURCES: Source[] = [
  { name: "SWE-agent", labelled: true, records: "26f1e4f2e1f4e2f1e6f3e42f5e2f1e100f" },
  { name: "SWE-smith", labelled: true, records: "8e4f5e3f2e1f1e1f1e2f11e1f4e1f5e7f15e2f6e1f3e1f10e1f3e6f2e4f1e2f1e4f1e2f2e5f1e1f1e1f1e5f1e3f1e2f2e1f1e1f1e6f1e4f1e5f1e2f1e2f2e2f1e1f2e6f1e2f2e1f3e2f" },
  { name: "OpenHands", labelled: true, records: "1f1e1f3e1f1e2f5e1f3e2f1e5f1o1f1e2f3e1o2f2e5f1o1f1e1f1e3f1o1f1e1f2e1f1e3f1o2e2f1e3o1e2f4e1o1f11e1f1e4f1e1f1o1e1f1e2o7e3f2e2f1e2f1e2o1f1e1o2e1f1e1o1f2e1f3e1o1e1o1e1f1o2f1e2f10e1f3e1o1f1e2f1e1o3f12e5f1o1e1o1e2f" },
  { name: "tau-bench", labelled: true, records: "2e3f5e1f5e1f2e2f1e3f3e4f2e2f1e1f1e1f2e5f1e1f7e1f1e2f1e3f1e7f5e1f1e1f2e3f6e1o3e1f1o2e1f2e2f4e3f2e1f1e3f1e1f2e1f5e4f3e1f1o1f1e1f2e3f3e4f1e2f2e1f1e2f1e13f1e1f1e15f1e1f1e1f2e1f" },
  { name: "Hermes", labelled: false, records: "17e1o6e1o2e1o3e1o26e1o3e1o2e1o8e2o1e2o4e1o8e1o4e1o6e1o2e2o21e1o13e2o1e1o14e2o1e1o6e3o1e1o11e1o10e1o" },
  { name: "Toucan", labelled: false, records: "200e" },
  { name: "Claude Code traces", labelled: false, records: "7e1o1e1o1e1o10e1o6e1o" },
  { name: "Harbor", labelled: false, records: "1e1o10e" },
];

export const decode = (records: string) =>
  [...records.matchAll(/(\d+)([efo])/g)].flatMap(([, n, kind]) => Array<Outcome>(Number(n)).fill(kind as Outcome));
