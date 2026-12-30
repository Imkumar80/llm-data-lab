import { useEffect, useRef, useState, type ReactNode } from "react";
import { ARMS, DIFFS } from "../data/benchmark";
import { SOURCES } from "../data/realLogs";

const REPO = "https://github.com/Imkumar80/llm-data-lab";
const COMMAND = "llm-data-lab prepare logs.jsonl -o training_data";
const TOTAL = 7;

function useSeen<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        setSeen(true);
        io.disconnect();
      }
    }, { threshold: 0.2 });
    io.observe(el);
    return () => io.disconnect();
  }, []);
  return [ref, seen] as const;
}

function Poster(props: { id: string; n: number; name: string; className: string; children: ReactNode }) {
  return (
    <section id={props.id} className={`poster grain flex flex-col px-6 py-5 sm:px-10 ${props.className}`}>
      <div className="label flex justify-between">
        <span>ldl</span>
        <span>{String(props.n).padStart(2, "0")} / {String(TOTAL).padStart(2, "0")} — {props.name}</span>
      </div>
      {props.children}
    </section>
  );
}

function Nav({ items }: { items: [string, string][] }) {
  return (
    <nav aria-label="Sections" className="label mt-auto flex flex-wrap justify-center gap-x-8 gap-y-3 pb-2 pt-10">
      {items.map(([href, text]) => (
        <a key={href} href={href} className="underline-offset-4 hover:underline">{text}</a>
      ))}
    </nav>
  );
}

function Chart() {
  const [ref, seen] = useSeen<HTMLDivElement>();
  const x = (v: number) => `${(v / 80) * 100}%`;
  return (
    <div ref={ref} className={seen ? "seen" : ""}>
      <p className="label mb-3 flex justify-between"><span>strict pass rate, 200 dev tasks</span><span>line = 95% interval</span></p>
      <div aria-hidden="true">
        {ARMS.map((a) => (
          <div key={a.id} className="grid grid-cols-[8.5rem_1fr_3.2rem] items-center gap-3 py-[5px] sm:grid-cols-[14rem_1fr_4rem]">
            <span className={`text-[13px] leading-tight sm:text-sm ${a.accent ? "font-extrabold" : "font-medium"}`}>{a.label}</span>
            <div className="relative h-6 border-l border-night/40">
              <div className={`bar absolute inset-y-0 left-0 ${a.accent ? "bg-klein" : "bg-night"}`} style={{ width: x(a.pct) }} />
              <div className="absolute top-1/2 h-[2px] -translate-y-1/2 bg-signal" style={{ left: x(a.lo), width: `calc(${x(a.hi)} - ${x(a.lo)})` }} />
              <div className="absolute top-1/4 h-1/2 w-[2px] bg-signal" style={{ left: x(a.lo) }} />
              <div className="absolute top-1/4 h-1/2 w-[2px] bg-signal" style={{ left: x(a.hi) }} />
            </div>
            <span className="label text-right">{a.pct.toFixed(1)}%</span>
          </div>
        ))}
      </div>
      <table className="sr-only">
        <caption>Strict pass rate by training arm, with 95% interval</caption>
        <thead><tr><th>Arm</th><th>Pass rate</th><th>Low</th><th>High</th></tr></thead>
        <tbody>{ARMS.map((a) => <tr key={a.id}><td>{a.label}</td><td>{a.pct}</td><td>{a.lo}</td><td>{a.hi}</td></tr>)}</tbody>
      </table>
    </div>
  );
}

function Command() {
  const [state, setState] = useState<"copy" | "copied" | "select the text to copy">("copy");
  const copy = () => {
    // The clipboard is missing when the page is not served over HTTPS or localhost.
    const written = navigator.clipboard?.writeText(COMMAND) ?? Promise.reject();
    written.then(() => setState("copied"), () => setState("select the text to copy"));
  };
  return (
    <div className="mx-auto mt-10 flex max-w-full flex-col items-stretch bg-night text-left text-bone sm:w-fit sm:flex-row">
      <code className="px-5 py-4 font-mono text-[13px] leading-relaxed break-words sm:text-base">{COMMAND}</code>
      <button type="button" onClick={copy} className="label cursor-pointer bg-lime px-5 py-3 text-night hover:bg-white">
        <span aria-live="polite">{state}</span>
      </button>
    </div>
  );
}

const PARTS = [
  ["exported", "exported for SFT", "bg-klein"],
  ["failed", "failed runs", "bg-[#f2a900]"],
  ["other", "broken, cut off or otherwise unusable", "bg-signal"],
] as const;

function Sources() {
  const [ref, seen] = useSeen<HTMLDivElement>();
  return (
    <div ref={ref} className={seen ? "seen" : ""}>
      <ul className="label mb-4 flex flex-wrap gap-x-6 gap-y-2" aria-hidden="true">
        {PARTS.map(([key, text, cls]) => <li key={key} className="flex items-center gap-2"><span className={`size-3 ${cls}`} />{text}</li>)}
      </ul>
      <div aria-hidden="true">
        {SOURCES.map((s) => {
          const total = s.exported + s.failed + s.other;
          return (
            <div key={s.name} className="grid grid-cols-[7.5rem_1fr_4.5rem] items-center gap-3 py-[5px] sm:grid-cols-[11rem_1fr_5.5rem]">
              <span className="text-[13px] font-medium leading-tight sm:text-sm">{s.name}{s.labelled ? "" : " *"}</span>
              <div className="bar flex h-6 gap-[2px]">
                {PARTS.map(([key, , cls]) => s[key] > 0 && <div key={key} className={cls} style={{ width: `${(s[key] / total) * 100}%` }} />)}
              </div>
              <span className="label whitespace-nowrap text-right tracking-normal!">{s.exported} of {total}</span>
            </div>
          );
        })}
      </div>
      <table className="sr-only">
        <caption>What happened to the records from each source</caption>
        <thead><tr><th>Source</th><th>Exported</th><th>Failed runs</th><th>Broken, cut off or otherwise unusable</th><th>Has a success field</th></tr></thead>
        <tbody>{SOURCES.map((s) => <tr key={s.name}><td>{s.name}</td><td>{s.exported}</td><td>{s.failed}</td><td>{s.other}</td><td>{s.labelled ? "Yes" : "No"}</td></tr>)}</tbody>
      </table>
      <p className="mt-5 max-w-xl text-sm leading-snug">* No success field, so every run was treated as a good one. Those counts say nothing about quality. Of the failed runs, 39 were also used as the rejected side of a DPO pair: 15 from SWE-agent and 24 from tau-bench.</p>
    </div>
  );
}

const sign = (v: number) => (v > 0 ? `+${v.toFixed(1)}` : v.toFixed(1));

const LOGS: [string, string][] = [
  ["Where it helps", "Reading different layouts into one format, finding broken conversations, hiding secrets it recognises, and refusing DPO pairs that compare different tasks."],
  ["Where it does not", "Choosing runs. On three clean datasets with a success field, a ten-line script kept the same number."],
  ["How it was checked", "A separate script compared every exported row with its raw record and found nothing lost, apart from marked redactions and corrected roles. Nobody independent has reviewed the results yet."],
];

const LIMITS: [string, string][] = [
  ["Safer refusals.", "Every model, even the untrained one, made an unwanted or wrong change in 60 to 66% of its attempts at tasks it should have refused."],
  ["That the other cleaning steps help.", "This simulated data has little mess, and two of the three quarantine rules never fired."],
  ["Why raw data did worse.", "Raw arms keep failed attempts and also train on tool outputs. These runs do not separate the two."],
  ["That it holds elsewhere.", "Three training seeds, but all on the same training data and the same 200 tasks from one simulated shop. An earlier run with 70 training tasks was inconclusive."],
];

const NOTES: Record<string, string> = { prepare: "ingest + curate", ingest: "read and redact", curate: "check and export" };

const VERDICTS: [string, string][] = [
  ["GENUINE_PASS", "bg-[#1f9d55] text-white"],
  ["GENUINE_FAIL", "bg-[#f2a900] text-night"],
  ["INFRA", "bg-signal text-white"],
  ["VOID", "bg-[#64748b] text-white"],
  ["PENDING", "bg-[#2563eb] text-white"],
  ["STALE", "bg-[#7c3aed] text-white"],
];

export default function Landing() {
  // The page is built after load, so the browser cannot jump to a #section link by itself.
  useEffect(() => {
    const id = location.hash.slice(1);
    if (id && !id.startsWith("/")) document.getElementById(id)?.scrollIntoView({ behavior: "instant" });
  }, []);
  return (
    <main className="text-night">
      <Poster id="top" n={1} name="name" className="bg-klein text-white">
        <a href="#result" className="label absolute right-0 top-1/2 hidden sm:block -translate-y-1/2 bg-night px-2 py-4 text-bone [writing-mode:vertical-rl]">
          dev results — dec 2026
        </a>
        <div className="my-auto text-center">
          <h1 className="huge text-[clamp(4.5rem,17vw,15rem)]">LLM<br /><i>Data Lab.</i></h1>
          <p className="mx-auto mt-8 max-w-lg text-lg leading-snug sm:text-xl">Turns AI-agent logs into SFT and DPO training files, checks them, and tells you why each group of records was left out.</p>
          <Command />
        </div>
        <Nav items={[["#logs", "real logs"], ["#result", "benchmark"], ["#pipeline", "pipeline"], [REPO, "github"]]} />
      </Poster>

      <Poster id="logs" n={2} name="real logs" className="bg-bone">
        <div className="my-auto py-10">
          <h2 className="huge text-[clamp(2.6rem,9vw,8.5rem)] leading-[1.02]!">Eight kinds of log.<br /><span className="text-klein">All eight now work.</span></h2>
          <div className="mt-10 grid gap-10 lg:grid-cols-[1fr_1.1fr] lg:gap-16">
            <div className="max-w-xl">
              <p className="font-serif text-2xl leading-tight sm:text-3xl">We ran it on 1,242 records from eight public sources. At first, none of them gave a single training row. After the fixes, 720 became SFT rows.</p>
              <dl className="mt-8 divide-y divide-night/20 border-y border-night/20">
                {LOGS.map(([head, body]) => (
                  <div key={head} className="py-3">
                    <dt className="font-extrabold tracking-tight">{head}</dt>
                    <dd className="mt-1 text-[15px] leading-snug">{body}</dd>
                  </div>
                ))}
              </dl>
            </div>
            <div className="lg:pt-2">
              <Sources />
              <a className="mt-6 inline-block font-extrabold underline underline-offset-4" href={`${REPO}/blob/main/docs/real_logs_report.md`}>Read the full report</a>
            </div>
          </div>
        </div>
        <Nav items={[["#top", "top"], ["#result", "benchmark"]]} />
      </Poster>

      <Poster id="result" n={3} name="benchmark" className="bg-white">
        <div className="my-auto grid gap-10 py-10 lg:grid-cols-[1fr_1.1fr] lg:gap-16">
          <div>
            <p className="huge text-[clamp(4.5rem,14vw,12rem)]">65.7%</p>
            <p className="huge ital mt-2 text-[clamp(2.5rem,7vw,6rem)] text-klein">vs 49.3%.</p>
            <h2 className="mt-8 max-w-lg font-serif text-3xl leading-tight sm:text-4xl">
              Curated agent data beat raw data. It did <em>not</em> beat simply keeping the passing attempts.
            </h2>
            <ul className="mt-8 max-w-lg divide-y divide-night/20 border-y border-night/20">
              {DIFFS.map((d) => (
                <li key={d.label} className="flex justify-between gap-4 py-2 text-sm">
                  <span>{d.label}</span>
                  <span className="label whitespace-nowrap">{sign(d.points)} pts ({d.lo.toFixed(1)} to {d.hi.toFixed(1)})</span>
                </li>
              ))}
            </ul>
          </div>
          <div className="self-center">
            <Chart />
            <p className="label mt-6 leading-relaxed">qwen3-4b · simulated shop · average of three training seeds. intervals cover the choice of tasks only, not differences between seeds. the held-out test split has not been used.</p>
          </div>
        </div>
        <Nav items={[["#logs", "back"], ["#limits", "what it does not show"]]} />
      </Poster>

      <Poster id="limits" n={4} name="limits" className="bg-signal text-white">
        <div className="my-auto py-10">
          <h2 className="huge text-[clamp(3.5rem,11vw,10rem)]">What it does <i>not</i> show.</h2>
          <ol className="mt-10 grid max-w-5xl gap-x-12 gap-y-6 sm:grid-cols-2">
            {LIMITS.map(([head, body], i) => (
              <li key={head} className="border-t border-white/60 pt-3">
                <span className="label">0{i + 1}</span>
                <p className="mt-1 text-xl font-extrabold tracking-tight">{head}</p>
                <p className="mt-1 text-[15px] leading-snug">{body}</p>
              </li>
            ))}
          </ol>
        </div>
        <Nav items={[["#result", "back"], ["#pipeline", "pipeline"]]} />
      </Poster>

      <Poster id="pipeline" n={5} name="pipeline" className="bg-night text-bone">
        <div className="my-auto py-10">
          <h2 className="huge text-[clamp(3.5rem,11vw,10rem)]">Every step is a <i className="text-lime">file.</i></h2>
          <p className="mt-6 max-w-xl text-lg">Every stage writes a file you can open: JSONL for text, Parquet or JSONL for agent logs. Reports record counts, checksums, settings and why records were rejected. Training stays in Transformers or TRL.</p>
          <div className="mt-10 grid gap-10 md:grid-cols-2">
            {[
              ["corpus", ["clean", "dedupe", "filter", "split", "stats", "overlap", "manifest"]],
              ["agent logs", ["prepare", "ingest", "curate"]],
            ].map(([title, steps]) => (
              <div key={title as string}>
                <p className="label mb-3 text-lime">{title as string}</p>
                <ol className="divide-y divide-bone/20 border-y border-bone/20 font-mono text-sm">
                  {(steps as string[]).map((s, i) => (
                    <li key={s} className="flex flex-wrap gap-x-4 py-2"><span className="text-bone/60" aria-hidden="true">{title === "corpus" ? i + 1 : "–"}</span><span>llm-data-lab {s}</span>{NOTES[s] && <span className="text-bone/70">{NOTES[s]}</span>}</li>
                  ))}
                </ol>
              </div>
            ))}
          </div>
          <p className="label mt-8 text-lime">exports → cpt text · sft conversations · dpo preference pairs</p>
        </div>
        <Nav items={[["#limits", "back"], ["#studio", "studio"]]} />
      </Poster>

      <Poster id="studio" n={6} name="studio" className="bg-lime">
        <div className="my-auto py-10">
          <h2 className="huge text-[clamp(3.5rem,11vw,10rem)]">Trajectory <i>Studio.</i></h2>
          <p className="mt-6 text-2xl font-extrabold tracking-tight">Planned. Not built yet.</p>
          <p className="mt-3 max-w-xl text-lg">One command will open your logs in the browser and show where every record went, and why. It will run only on your computer, work offline, and leave the original file unchanged.</p>
          <ul className="mt-8 flex flex-wrap gap-2" aria-label="Verdict states">
            {VERDICTS.map(([name, cls]) => <li key={name} className={`label rounded-sm px-2.5 py-1.5 normal-case! ${cls}`}>{name}</li>)}
          </ul>
        </div>
        <Nav items={[["#pipeline", "back"], ["#end", "links"]]} />
      </Poster>

      <Poster id="end" n={7} name="links" className="bg-klein text-white">
        <div className="my-auto py-10">
          <h2 className="huge text-[clamp(3.5rem,11vw,10rem)]">Read the <i>code.</i></h2>
          <ul className="mt-10 max-w-md divide-y divide-white/30 border-y border-white/30 text-lg font-extrabold tracking-tight">
            {[["GitHub", REPO], ["Real-logs report", `${REPO}/blob/main/docs/real_logs_report.md`], ["Architecture", `${REPO}/blob/main/docs/architecture.md`], ["Decision records", `${REPO}/tree/main/docs/adr`], ["Benchmark setup", `${REPO}/blob/main/examples/tool_sim/README.md`]].map(([t, h]) => (
              <li key={t}><a className="flex justify-between py-3 hover:underline" href={h}>{t}<span aria-hidden="true">↗</span></a></li>
            ))}
          </ul>
        </div>
        <p className="label pb-2">mit license · early research software</p>
      </Poster>
    </main>
  );
}
