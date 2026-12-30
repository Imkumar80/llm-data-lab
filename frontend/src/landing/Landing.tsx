import { useEffect, useRef, useState, type ReactNode } from "react";
import { ARMS, DIFFS } from "../data/benchmark";

const REPO = "https://github.com/Imkumar80/llm-data-lab";
const TOTAL = 6;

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
    <nav aria-label="Sections" className="label mt-auto flex justify-center gap-8 pb-2 pt-10">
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

const sign = (v: number) => (v > 0 ? `+${v.toFixed(1)}` : v.toFixed(1));

const LIMITS: [string, string][] = [
  ["Safer refusals.", "Every model, even the untrained one, made an unwanted or wrong change in 60 to 66% of its attempts at tasks it should have refused."],
  ["That the other cleaning steps help.", "This simulated data has little mess, and two of the three quarantine rules never fired."],
  ["Why raw data did worse.", "Raw arms keep failed attempts and also train on tool outputs. These runs do not separate the two."],
  ["That it holds elsewhere.", "Three training seeds, but all on the same training data and the same 200 tasks from one simulated shop. An earlier run with 70 training tasks was inconclusive."],
];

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
        <a href="#result" className="label absolute right-0 top-1/2 -translate-y-1/2 bg-night px-2 py-4 text-bone [writing-mode:vertical-rl]">
          dev results — dec 2026
        </a>
        <div className="my-auto text-center">
          <h1 className="huge text-[clamp(4.5rem,17vw,15rem)]">LLM<br /><i>Data Lab.</i></h1>
          <p className="mx-auto mt-8 max-w-md text-sm sm:text-base">— reproducible data prep and quality checks for language-model datasets, and the agent traces behind them.</p>
        </div>
        <Nav items={[["#result", "result"], ["#pipeline", "pipeline"], ["#studio", "studio"], [REPO, "github"]]} />
      </Poster>

      <Poster id="result" n={2} name="result" className="bg-bone">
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
        <Nav items={[["#top", "top"], ["#limits", "what it does not show"]]} />
      </Poster>

      <Poster id="limits" n={3} name="limits" className="bg-signal text-white">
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

      <Poster id="pipeline" n={4} name="pipeline" className="bg-night text-bone">
        <div className="my-auto py-10">
          <h2 className="huge text-[clamp(3.5rem,11vw,10rem)]">Every step is a <i className="text-lime">file.</i></h2>
          <p className="mt-6 max-w-xl text-lg">Each stage reads and writes JSONL, so the data stays inspectable. Reports record counts, checksums, settings and why records were rejected. Training stays in Transformers or TRL.</p>
          <div className="mt-10 grid gap-10 md:grid-cols-2">
            {[
              ["corpus", ["clean", "dedupe", "filter", "split", "stats", "overlap", "manifest"]],
              ["agent traces", ["ingest", "curate"]],
            ].map(([title, steps]) => (
              <div key={title as string}>
                <p className="label mb-3 text-lime">{title as string}</p>
                <ol className="divide-y divide-bone/20 border-y border-bone/20 font-mono text-sm">
                  {(steps as string[]).map((s, i) => (
                    <li key={s} className="flex gap-4 py-2"><span className="text-bone/50">{i + 1}</span><span>llm-data-lab {s}</span></li>
                  ))}
                </ol>
              </div>
            ))}
          </div>
          <p className="label mt-8 text-lime">exports → cpt text · sft conversations · dpo preference pairs</p>
        </div>
        <Nav items={[["#limits", "back"], ["#studio", "studio"]]} />
      </Poster>

      <Poster id="studio" n={5} name="studio" className="bg-lime">
        <div className="my-auto py-10">
          <p className="label mb-4">planned — the api and ui are not built yet</p>
          <h2 className="huge text-[clamp(3.5rem,11vw,10rem)]">Trajectory <i>Studio.</i></h2>
          <p className="mt-6 max-w-xl text-lg">Open agent recordings locally, read them step by step, change a verdict or mask a step, then export training data. The original file is never changed; your edits go in a side file.</p>
          <ul className="mt-8 flex flex-wrap gap-2" aria-label="Verdict states">
            {VERDICTS.map(([name, cls]) => <li key={name} className={`label rounded-sm px-2.5 py-1.5 normal-case! ${cls}`}>{name}</li>)}
          </ul>
          <a href="#/studio" className="label mt-10 inline-block bg-night px-4 py-3 text-bone">open the studio →</a>
        </div>
        <Nav items={[["#pipeline", "back"], ["#end", "links"]]} />
      </Poster>

      <Poster id="end" n={6} name="links" className="bg-klein text-white">
        <div className="my-auto py-10">
          <h2 className="huge text-[clamp(3.5rem,11vw,10rem)]">Read the <i>code.</i></h2>
          <ul className="mt-10 max-w-md divide-y divide-white/30 border-y border-white/30 text-lg font-extrabold tracking-tight">
            {[["GitHub", REPO], ["Architecture", `${REPO}/blob/main/docs/architecture.md`], ["Decision records", `${REPO}/tree/main/docs/adr`], ["Benchmark setup", `${REPO}/blob/main/examples/tool_sim/README.md`]].map(([t, h]) => (
              <li key={t}><a className="flex justify-between py-3 hover:underline" href={h}>{t}<span aria-hidden="true">↗</span></a></li>
            ))}
          </ul>
        </div>
        <p className="label pb-2">mit license · early research software</p>
      </Poster>
    </main>
  );
}
