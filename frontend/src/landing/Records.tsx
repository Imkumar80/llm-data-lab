import { useMemo, useState } from "react";
import { decode, SOURCES, type Outcome } from "../data/realLogs";

const PARTS: [Outcome, string, string, string][] = [
  ["e", "exported for SFT", "exported for SFT", "bg-klein"],
  ["f", "failed runs", "a failed run", "bg-[#f2a900]"],
  ["o", "broken or unusable", "broken or unusable", "bg-signal"],
];
const PAIRED: Record<string, number> = { "SWE-agent": 15, "tau-bench": 24 };
const COLUMNS = 25;

const ALL = SOURCES.map((source) => {
  const records = decode(source.records);
  const count = Object.fromEntries(PARTS.map(([kind]) => [kind, records.filter((r) => r === kind).length])) as Record<Outcome, number>;
  return { ...source, list: records, count };
});

/** Pick a source to see its records one by one, in the order they come in the file or grouped by outcome. */
export default function Records() {
  const [picked, setPicked] = useState(2);
  const [sorted, setSorted] = useState(false);
  const [only, setOnly] = useState<Outcome | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const source = ALL[picked];
  const slots = useMemo(() => {
    const order = PARTS.flatMap(([kind]) => source.list.flatMap((r, i) => (r === kind ? [i] : [])));
    const slot: number[] = [];
    order.forEach((record, place) => { slot[record] = place; });
    return slot;
  }, [source]);
  const said = PARTS.filter(([kind]) => source.count[kind]).map(([kind, many]) => `${source.count[kind]} ${many}`).join(", ");
  return (
    <div>
      <ul className="label mb-3 flex flex-wrap gap-2" aria-label="Show only one outcome">
        {PARTS.map(([kind, many, , color]) => (
          <li key={kind}>
            <button type="button" aria-pressed={only === kind} onClick={() => setOnly(only === kind ? null : kind)} className={`label flex items-center gap-2 border-2 px-2.5 py-1.5 ${only === kind ? "border-night bg-white" : "border-transparent bg-night/5 hover:border-night/40"}`}>
              <span className={`size-3 ${color}`} />{many}
            </button>
          </li>
        ))}
      </ul>
      <div className="grid gap-x-8 gap-y-5 md:grid-cols-[1fr_1.15fr]">
        <div role="group" aria-label="Sources">
          {ALL.map((s, i) => (
            <button key={s.name} type="button" aria-pressed={i === picked} onClick={() => { setPicked(i); setHover(null); }}
              aria-label={`${s.name}: ${s.count.e} of ${s.list.length} exported`}
              className={`grid w-full grid-cols-[6.6rem_1fr_4.6rem] items-center gap-2 px-2 py-[7px] text-left ${i === picked ? "bg-night text-bone" : "hover:bg-night/8"}`}>
              <span className="text-sm font-semibold leading-tight">{s.name}{s.labelled ? "" : " *"}</span>
              <span className="flex h-5 gap-[2px]">
                {PARTS.map(([kind, , , color]) => s.count[kind] > 0 && <span key={kind} className={`transition-opacity duration-150 ${color} ${only && only !== kind ? "opacity-20" : ""}`} style={{ width: `${(s.count[kind] / s.list.length) * 100}%` }} />)}
              </span>
              <span className="label whitespace-nowrap text-right tracking-normal!">{s.count.e} of {s.list.length}</span>
            </button>
          ))}
        </div>
        <div>
          <div className="mb-2 flex items-baseline justify-between gap-3">
            <p className="text-lg font-extrabold tracking-tight">{source.name}</p>
            <button type="button" onClick={() => setSorted(!sorted)} className="label underline underline-offset-4 hover:no-underline">{sorted ? "show in file order" : "group by outcome"}</button>
          </div>
          <div className="cells" aria-hidden="true" onPointerLeave={() => setHover(null)}>
            {source.list.map((kind, i) => {
              const place = sorted ? slots[i] : i;
              const x = (place % COLUMNS) - (i % COLUMNS), y = Math.floor(place / COLUMNS) - Math.floor(i / COLUMNS);
              return <span key={i} onPointerEnter={() => setHover(i)} className={`cell ${PARTS.find(([k]) => k === kind)![3]} ${only && only !== kind ? "opacity-15" : ""}`} style={{ transform: `translate(${x * 100}%, ${y * 100}%)` }} />;
            })}
          </div>
          <p className="mt-3 min-h-11 text-[15px] leading-snug">
            {hover !== null ? <>Record {hover + 1}: {PARTS.find(([k]) => k === source.list[hover])![2]}.</> : <span aria-live="polite">{said}.{PAIRED[source.name] ? ` ${PAIRED[source.name]} of the failed runs were used in DPO pairs.` : ""}</span>}
          </p>
        </div>
      </div>
      <p className="mt-3 max-w-2xl text-sm leading-snug">One square is one record. * No success field, so every run was treated as a good one. Those counts say nothing about quality.</p>
    </div>
  );
}
