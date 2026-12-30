import filmFile from "../assets/film.mp4";
import filmPoster from "../assets/film.webp";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { ARMS, DIFFS } from "../data/benchmark";
import { EMAIL } from "../data/contact";
import { LARGE_LOG } from "../data/largeLog";
import overview from "../assets/overview.webp";
import records from "../assets/records.webp";
import run from "../assets/run.webp";
import pairs from "../assets/pairs.webp";
import tokens from "../assets/tokens.webp";
import Logo from "./Logo";
import Records from "./Records";
import Tokens from "./Tokens";

const REPO = "https://github.com/Imkumar80/llm-data-lab";
const TOTAL = 9;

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
      <div className="label flex items-center justify-between">
        <a href="#top" className={`-my-1 flex items-center gap-3 ${props.n === 1 ? "text-base" : ""}`}><Logo className={props.n === 1 ? "size-10" : "size-7"} />llm data lab</a>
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

const RAW = ARMS.find((a) => a.id === "raw")!;

function Benchmark() {
  const [ref, seen] = useSeen<HTMLDivElement>();
  const [picked, setPicked] = useState("curated");
  const arm = ARMS.find((a) => a.id === picked)!;
  const x = (v: number) => `${(v / 80) * 100}%`;
  return (
    <div className="my-auto grid gap-10 py-10 lg:grid-cols-[1fr_1.25fr] lg:gap-16">
      <div>
        <div aria-live="polite">
          <p className="label mb-3">{arm.label}, 95% interval {arm.lo.toFixed(1)} to {arm.hi.toFixed(1)}</p>
          <p className="huge text-[clamp(4.5rem,13vw,12rem)] tabular-nums">{arm.pct.toFixed(1)}%</p>
          <p className="huge ital mt-2 text-[clamp(2.2rem,6vw,5.5rem)] text-klein">{arm.id === "raw" ? "raw logs." : `vs ${RAW.pct.toFixed(1)}% raw.`}</p>
        </div>
        <h2 className="mt-8 max-w-xl font-serif text-3xl leading-tight sm:text-4xl">
          Curated agent data beat raw data. It did <em>not</em> beat simply keeping the passing attempts.
        </h2>
        <ul className="mt-7 max-w-xl divide-y divide-night/20 border-y border-night/20">
          {DIFFS.map((d) => (
            <li key={d.label} className="flex justify-between gap-4 py-2 text-[15px]">
              <span>{d.label}</span>
              <span className="label whitespace-nowrap">{sign(d.points)} pts ({d.lo.toFixed(1)} to {d.hi.toFixed(1)})</span>
            </li>
          ))}
        </ul>
      </div>
      <div ref={ref} className={`self-center ${seen ? "seen" : ""}`}>
        <p className="label mb-3 flex flex-wrap justify-between gap-x-6 px-2"><span>strict pass rate. pick a bar</span><span>red line = 95% interval</span></p>
        <div role="group" aria-label="Training data">
          {ARMS.map((a) => (
            <button key={a.id} type="button" aria-pressed={a.id === picked} aria-label={`${a.label}: ${a.pct.toFixed(1)}%, 95% interval ${a.lo.toFixed(1)} to ${a.hi.toFixed(1)}`} onClick={() => setPicked(a.id)}
              className="group grid w-full grid-cols-[7.5rem_1fr_3.4rem] items-center gap-3 px-2 py-2 text-left hover:bg-bone aria-pressed:bg-bone sm:grid-cols-[11rem_1fr_4rem]">
              <span className={`text-sm leading-tight sm:text-base ${a.id === picked ? "font-extrabold" : "font-medium"}`}>{a.label}</span>
              <span className="relative block h-9 border-l border-night/40">
                <span className={`bar absolute inset-y-0 left-0 ${a.id === picked ? "bg-klein" : "bg-night"}`} style={{ width: x(a.pct) }} />
                <span className="absolute top-1/2 h-[2px] -translate-y-1/2 bg-[#ff4a43]" style={{ left: x(a.lo), width: `calc(${x(a.hi)} - ${x(a.lo)})` }} />
                <span className="absolute top-1/4 h-1/2 w-[2px] bg-[#ff4a43]" style={{ left: x(a.lo) }} />
                <span className="absolute top-1/4 h-1/2 w-[2px] bg-[#ff4a43]" style={{ left: x(a.hi) }} />
              </span>
              <span className="label text-right">{a.pct.toFixed(1)}%</span>
            </button>
          ))}
        </div>
        <p className="mt-5 px-2 text-sm leading-snug">Qwen3-4B on 200 development tasks in a simulated shop, average of three training seeds. Intervals cover the choice of tasks only, not differences between seeds. The held-out test split has not been used.</p>
        <p className="mt-4 border-l-4 border-signal py-1 pl-4 text-[15px] leading-snug sm:ml-2"><strong className="font-extrabold">Limits:</strong> one simulated shop, with the same training data and 200 tasks for every seed. No model refused safely: all made an unwanted or wrong change in 60 to 66% of their attempts at tasks they should have refused. <a className="font-extrabold underline underline-offset-4" href={`${REPO}#benchmark-does-curated-data-train-a-better-agent`}>Read all the limits</a></p>
      </div>
    </div>
  );
}

function Command({ text, className = "" }: { text: string; className?: string }) {
  const [state, setState] = useState<"copy" | "copied" | "select the text to copy">("copy");
  useEffect(() => setState("copy"), [text]);
  const copy = () => {
    // The clipboard is missing when the page is not served over HTTPS or localhost.
    const written = navigator.clipboard?.writeText(text) ?? Promise.reject();
    written.then(() => setState("copied"), () => setState("select the text to copy"));
  };
  return (
    <div className={`flex max-w-full flex-col items-stretch border-2 border-night bg-night text-left text-bone sm:w-fit sm:flex-row ${className}`}>
      <code className="px-5 py-4 font-mono text-[13px] leading-relaxed wrap-anywhere sm:text-base">{text}</code>
      <button type="button" onClick={copy} aria-label={`Copy: ${text}`} className="label bg-lime px-5 py-3 text-night hover:bg-white">
        <span aria-live="polite">{state}</span>
      </button>
    </div>
  );
}

/** Buttons that swap one view for another. */
function Choices({ label, items, picked, onPick, className = "", on, off }: { label: string; items: string[]; picked: number; onPick: (i: number) => void; className?: string; on: string; off: string }) {
  return (
    <div role="group" aria-label={label} className={`flex flex-wrap gap-2 ${className}`}>
      {items.map((item, i) => <button key={item} type="button" aria-pressed={i === picked} onClick={() => onPick(i)} className={`px-4 py-2.5 font-extrabold tracking-tight ${i === picked ? on : off}`}>{item}</button>)}
    </div>
  );
}

const START: [string, string][] = [["Install", `uv tool install "llm-data-lab[trajectories] @ ${REPO}/archive/refs/heads/main.zip"`], ["In the browser", "llm-data-lab studio"], ["In the terminal", "llm-data-lab prepare logs.jsonl -o training_data"]];

function Film() {
  const box = useRef<HTMLDialogElement>(null), film = useRef<HTMLVideoElement>(null);
  return (
    <>
      <button type="button" onClick={() => { box.current?.showModal(); void film.current?.play(); }} className="mt-4 inline-flex min-h-11 items-center gap-3 border-2 border-white px-4 text-[15px] font-bold hover:bg-white hover:text-klein">
        <svg viewBox="0 0 12 14" className="h-3.5 w-3" aria-hidden="true"><path d="M0 0l12 7-12 7z" fill="currentColor" /></svg>Watch the video, 42 seconds
      </button>
      <dialog ref={box} aria-label="Video about LLM Data Lab" onClose={() => film.current?.pause()} onClick={(e) => e.target === box.current && box.current.close()} className="m-auto w-[min(94vw,160svh)] max-w-none bg-night p-0 text-bone backdrop:bg-night/80">
        <video ref={film} src={filmFile} poster={filmPoster} controls muted playsInline preload="none" className="block aspect-video w-full" />
        <button type="button" onClick={() => box.current?.close()} className="min-h-11 w-full bg-lime font-bold text-night">Close</button>
      </dialog>
    </>
  );
}

function Start() {
  const [picked, setPicked] = useState(0);
  return (
    <div className="mt-7">
      <Choices label="Get started" items={START.map(([name]) => name)} picked={picked} onPick={setPicked} className="justify-center" on="bg-white text-klein" off="hover:bg-white/15" />
      <Command text={START[picked][1]} className="mx-auto mt-3 lg:max-w-3xl" />
      <p className="mt-3 text-[15px]">{picked === 0 ? <>Needs <a className="underline underline-offset-4" href="https://docs.astral.sh/uv/getting-started/installation/">uv</a>, or <a className="underline underline-offset-4" href={`${REPO}#quickstart`}>use pip</a>. Python 3.11 or newer.</> : "Runs on your computer. Your logs stay there."}</p>
      <Film />
    </div>
  );
}

// Every command here was run as written. The files are the ones it made.
const COMMANDS: { name: string; group: "agent logs" | "text"; what: string; args: string; files: string[] }[] = [
  { name: "prepare", group: "agent logs", what: "Turns agent logs into training files in one step: it reads, redacts, checks and exports them.", args: "logs.jsonl -o training_data", files: ["sft_trl.train.parquet", "sft_trl.val.parquet", "dpo_pairs.train.parquet", "dpo_pairs.val.parquet", "curated.parquet", "audit_report.json"] },
  { name: "ingest", group: "agent logs", what: "The first half of prepare. Reads the logs, redacts secrets it recognises and writes a catalog.", args: "logs.jsonl --adapter openai_jsonl -o catalog.parquet", files: ["catalog.parquet"] },
  { name: "curate", group: "agent logs", what: "The second half of prepare. Checks the catalog with your settings and exports what passes.", args: "catalog.parquet -c curate.yaml -o training_data", files: ["training_data/"] },
  { name: "clean", group: "text", what: "Cleans and validates a plain-text corpus.", args: "--input raw.jsonl --output clean.jsonl", files: ["clean.jsonl"] },
  { name: "dedupe", group: "text", what: "Removes exact duplicates.", args: "--input clean.jsonl --output unique.jsonl", files: ["unique.jsonl"] },
  { name: "filter", group: "text", what: "Applies your quality rules and records why documents were rejected.", args: "--input unique.jsonl --output kept.jsonl --report filter_report.json", files: ["kept.jsonl", "filter_report.json"] },
  { name: "split", group: "text", what: "Divides documents into training and validation parts, the same way every time.", args: "--input kept.jsonl --train train.jsonl --validation val.jsonl", files: ["train.jsonl", "val.jsonl"] },
  { name: "stats", group: "text", what: "Counts documents, characters and, if you name a tokenizer, tokens.", args: "--input train.jsonl --output stats.json", files: ["stats.json"] },
  { name: "overlap", group: "text", what: "Looks for text shared between the parts.", args: "--split train=train.jsonl --split val=val.jsonl --output overlap.json", files: ["overlap.json"] },
  { name: "manifest", group: "text", what: "Records checksums and settings, so the run can be repeated.", args: "--input train.jsonl --output manifest.json", files: ["manifest.json"] },
];

function Pipeline() {
  const [picked, setPicked] = useState(0);
  const step = COMMANDS[picked];
  return (
    <div className="mt-9 grid gap-8 lg:grid-cols-[1fr_1.6fr] lg:gap-14">
      <div className="space-y-6">
        {(["agent logs", "text"] as const).map((group) => (
          <div key={group} role="group" aria-label={`Commands for ${group}`}>
            <p className="label mb-2 text-lime">{group}</p>
            <div className="flex flex-wrap gap-2">
              {COMMANDS.map((c, i) => c.group === group && <button key={c.name} type="button" aria-pressed={i === picked} onClick={() => setPicked(i)} className={`px-4 py-2.5 font-mono text-[15px] ${i === picked ? "bg-lime text-night" : "bg-bone/10 hover:bg-bone/25"}`}>{c.name}</button>)}
            </div>
          </div>
        ))}
        <p className="max-w-md text-bone/80">Text steps write JSONL. Agent logs become Parquet or JSONL. Training stays in Transformers or TRL.</p>
      </div>
      <div className="flex min-h-[21rem] flex-col bg-bone p-6 text-night sm:p-8" aria-live="polite">
        <p className="max-w-2xl font-serif text-2xl leading-tight sm:text-3xl">{step.what}</p>
        <Command text={`llm-data-lab ${step.name} ${step.args}`} className="mt-6" />
        <p className="label mb-2 mt-auto pt-6">writes</p>
        <ul className="flex flex-wrap gap-2">
          {step.files.map((file) => <li key={file} className="bg-klein px-3 py-1.5 font-mono text-sm text-white">{file}</li>)}
        </ul>
      </div>
    </div>
  );
}

const SCREENS: [string, string, string, string][] = [
  ["Overview", overview, "See how many records were exported, how many were left out, and the reason for each one.", "A chart that splits 17 made-up records into 7 exported for SFT, 3 failed runs, 3 with broken tool calls and 4 others."],
  ["Records", records, "Search the text, or show only the records with one outcome.", "A table of made-up records, each with its outcome and reason."],
  ["One run", run, "Open a run at the message that caused the problem, with recognised secrets hidden.", "The messages of a made-up run, with the faulty tool call marked in red."],
  ["DPO pairs", pairs, "Put the passing and the failing run of a task side by side.", "A passing and a failing made-up run of the same task, side by side."],
  ["Tokens", tokens, "Pick a major model or type any name from Hugging Face, and see which conversations are too long for it.", "Token counts for the made-up example, with a chart of conversation lengths against a chosen limit."],
];

function Studio() {
  const [picked, setPicked] = useState(0);
  return (
    <div className="my-auto grid items-center gap-10 py-10 lg:grid-cols-[1fr_1.55fr] lg:gap-14">
      <div>
        <h2 className="huge text-[clamp(3.5rem,8vw,8rem)]">Trajectory <i>Studio.</i></h2>
        <p className="mt-6 max-w-md text-lg leading-snug">One command opens it in your browser. Your logs never leave your computer, and your original file is never changed.</p>
        <Command text="llm-data-lab studio" className="mt-6" />
        <Choices label="Studio screens" items={SCREENS.map(([name]) => name)} picked={picked} onPick={setPicked} className="mt-8" on="bg-night text-lime" off="bg-night/10 hover:bg-night/20" />
        <p className="mt-4 min-h-14 max-w-md font-serif text-2xl leading-tight" aria-live="polite">{SCREENS[picked][2]}</p>
      </div>
      <div className="grid border-[6px] border-night bg-night">
        {SCREENS.map(([name, src, , alt], i) => <img key={name} src={src} alt={i === picked ? alt : ""} aria-hidden={i !== picked} width={1440} height={900} className={`col-start-1 row-start-1 h-auto w-full transition-opacity duration-200 ${i === picked ? "" : "opacity-0"}`} />)}
      </div>
    </div>
  );
}

const clock = (s: number) => (s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`);

function LargeLogs() {
  const [picked, setPicked] = useState(3);
  const row = LARGE_LOG[picked];
  const measures: [string, number[], (v: number) => string][] = [["Time", row.time, clock], ["Peak memory", row.memory, (v) => `${v.toFixed(1)} GB`]];
  return (
    <div className="my-auto py-10">
      <h2 className="huge text-[clamp(2.8rem,9vw,9rem)]"><span className="text-klein">{row.size}</span> in <i>{clock(row.time[1])}.</i></h2>
      <Choices label="Log size" items={LARGE_LOG.map((r) => r.size)} picked={picked} onPick={setPicked} className="mt-9" on="bg-klein text-white" off="bg-night/8 hover:bg-night/20" />
      <div className="mt-8 grid gap-10 lg:grid-cols-2 lg:gap-16" aria-live="polite">
        {measures.map(([name, [before, now], show]) => (
          <div key={name}>
            <h3 className="mb-3 text-2xl font-extrabold tracking-tight">{name}</h3>
            {([["before", before, "bg-night"], ["now", now, "bg-klein"]] as const).map(([when, value, color]) => (
              <div key={when} className="mb-3">
                <p className="mb-1 flex justify-between text-lg"><span>{when === "now" ? "Now" : "Before the rewrite"}</span><span className="font-extrabold tabular-nums">{show(value)}</span></p>
                <div className="h-12 bg-night/8"><div className={`grow h-full ${color}`} style={{ transform: `scaleX(${value / before})` }} /></div>
              </div>
            ))}
          </div>
        ))}
      </div>
      <p className="mt-6 max-w-3xl text-lg leading-snug">These are times for the prepare command on a public log of coding-agent runs. Every output row stayed the same. In the studio, the 5 GB log took 8 min 24 s from upload to results.</p>
      <p className="mt-3 max-w-3xl text-[15px] leading-snug">One run per size on one dataset, on a shared 32-thread computer. Nothing above 5 GB was tried. <a className="font-extrabold underline underline-offset-4" href={`${REPO}/blob/main/docs/large_log_benchmark.md`}>Read the benchmark</a></p>
    </div>
  );
}

const sign = (v: number) => (v > 0 ? `+${v.toFixed(1)}` : v.toFixed(1));

const LOGS: [string, string][] = [
  ["Where it helps", "Reading different layouts into one format, finding broken conversations, hiding secrets it recognises, and refusing DPO pairs that compare different tasks."],
  ["Where it does not", "Choosing runs. On three clean datasets with a success field, a ten-line script kept the same number."],
  ["How it was checked", "A separate script compared every exported row with its raw record and found nothing lost, apart from marked redactions and corrected roles. Nobody independent has reviewed the results yet."],
];

// From docs/BUILD_PLAN.md and docs/real_logs_report.md. Only the first step is unfinished.
const NEXT: { step: string; ready: boolean; body: string }[] = [
  { step: "Read the runs", ready: false, body: "Readers that load runs straight from RL environment tools. Harbor job folders already load, but were only tested on made-up jobs, so real ones come first. Nacra rollouts are planned after that." },
  { step: "Keep the reward", ready: true, body: "Every run can carry its reward. If the tool detects that the environment broke, it sets the run aside with no reward, so the crash does not count as a zero." },
  { step: "Check and export", ready: true, body: "The same checks apply. Good runs become SFT rows, and a pass and a fail on the same task become a DPO pair." },
];

function Next() {
  return (
    <div className="my-auto py-10">
      <p className="label mb-4">coming soon</p>
      <h2 className="huge text-[clamp(3rem,9vw,9rem)]">RL environment <i>runs.</i></h2>
      <p className="mt-6 max-w-2xl font-serif text-2xl leading-tight sm:text-3xl">In an RL environment, an agent tries the same task many times and each try gets a reward. Next, the tool will turn those runs into checked training files too.</p>
      <ol className="mt-10 grid gap-3 lg:grid-cols-3">
        {NEXT.map(({ step, ready, body }) => (
          <li key={step} className={`border-[3px] border-night p-6 ${ready ? "bg-night text-bone" : "border-dashed"}`}>
            <p className={`label ${ready ? "text-lime" : ""}`}>{ready ? "works today" : "partly built, more planned"}</p>
            <h3 className="mt-3 text-3xl font-extrabold tracking-tight">{step}</h3>
            <p className="mt-3 text-[17px] leading-snug">{body}</p>
          </li>
        ))}
      </ol>
      <p className="mt-6 text-lg leading-snug">Do you have real environment runs to share, or a format you need? <a className="font-extrabold underline underline-offset-4" href={`${REPO}/issues`}>Tell me on GitHub</a></p>
    </div>
  );
}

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
          <h1 className="huge text-[clamp(4.5rem,min(17vw,22svh),15rem)]">LLM<br /><i>Data Lab.</i></h1>
          <p className="mx-auto mt-8 max-w-lg text-lg leading-snug sm:text-xl">Turns AI-agent logs into SFT and DPO training files, checks them, and tells you why each record was left out.</p>
          <Start />
        </div>
        <Nav items={[["#logs", "real logs"], ["#result", "benchmark"], ["#studio", "studio"], ["#tokens", "tokens"], ["#large", "large logs"], ["#next", "coming soon"], ["#end", "contact"], [REPO, "github"]]} />
      </Poster>

      <Poster id="logs" n={2} name="real logs" className="bg-bone">
        <div className="my-auto py-8">
          <h2 className="huge text-[clamp(2.6rem,6.6vw,6.6rem)] leading-[1.02]!">Eight kinds of log.<br /><span className="text-klein">All eight now work.</span></h2>
          <div className="mt-8 grid gap-10 lg:grid-cols-[1fr_1.75fr] lg:gap-14">
            <div className="max-w-xl">
              <p className="font-serif text-2xl leading-tight">We ran it on 1,242 records from eight public sources. At first, none of them gave a single training row. After the fixes, 720 became SFT rows.</p>
              <dl className="mt-6 divide-y divide-night/20 border-y border-night/20">
                {LOGS.map(([head, body]) => (
                  <div key={head} className="py-2.5">
                    <dt className="font-extrabold tracking-tight">{head}</dt>
                    <dd className="mt-0.5 text-[15px] leading-snug">{body}</dd>
                  </div>
                ))}
              </dl>
              <a className="mt-5 inline-block font-extrabold underline underline-offset-4" href={`${REPO}/blob/main/docs/real_logs_report.md`}>Read the full report</a>
            </div>
            <Records />
          </div>
        </div>
        <Nav items={[["#top", "top"], ["#result", "benchmark"]]} />
      </Poster>

      <Poster id="result" n={3} name="benchmark" className="bg-white">
        <Benchmark />
        <Nav items={[["#logs", "back"], ["#pipeline", "pipeline"]]} />
      </Poster>

      <Poster id="pipeline" n={4} name="pipeline" className="bg-night text-bone">
        <div className="my-auto py-10">
          <h2 className="huge text-[clamp(3.2rem,9vw,8.5rem)]">Every step is a <i className="text-lime">file.</i></h2>
          <Pipeline />
        </div>
        <Nav items={[["#result", "back"], ["#studio", "studio"]]} />
      </Poster>

      <Poster id="studio" n={5} name="studio" className="bg-lime">
        <Studio />
        <Nav items={[["#pipeline", "back"], ["#tokens", "tokens"]]} />
      </Poster>

      <Poster id="tokens" n={6} name="tokens" className="bg-night text-bone">
        <Tokens />
        <Nav items={[["#studio", "back"], ["#large", "large logs"]]} />
      </Poster>

      <Poster id="large" n={7} name="large logs" className="bg-bone">
        <LargeLogs />
        <Nav items={[["#tokens", "back"], ["#next", "coming soon"]]} />
      </Poster>

      <Poster id="next" n={8} name="coming soon" className="bg-lime">
        <Next />
        <Nav items={[["#large", "back"], ["#end", "links and contact"]]} />
      </Poster>

      <Poster id="end" n={9} name="links and contact" className="bg-klein text-white">
        <div className="my-auto py-10">
          <h2 className="huge text-[clamp(3.5rem,11vw,10rem)]">Read the <i>code.</i></h2>
          <div className="mt-10 grid gap-12 lg:grid-cols-[1.15fr_1fr] lg:gap-16">
            <ul className="divide-y divide-white/30 border-y border-white/30 text-2xl font-extrabold tracking-tight sm:text-3xl">
              {[["GitHub", REPO], ["Real-logs report", `${REPO}/blob/main/docs/real_logs_report.md`], ["5 GB benchmark", `${REPO}/blob/main/docs/large_log_benchmark.md`], ["Architecture", `${REPO}/blob/main/docs/architecture.md`], ["Decision records", `${REPO}/tree/main/docs/adr`], ["Benchmark setup", `${REPO}/blob/main/examples/tool_sim/README.md`]].map(([t, h]) => (
                <li key={t}><a className="flex justify-between py-3 hover:bg-white hover:px-4 hover:text-klein" href={h}>{t}<span aria-hidden="true">↗</span></a></li>
              ))}
            </ul>
            <div id="contact" className="self-center">
              <p className="label mb-3">author</p>
              <h3 className="text-4xl font-extrabold tracking-tight sm:text-5xl">Kumar R Shet</h3>
              <p className="mt-5 max-w-lg font-serif text-2xl leading-tight">I would like your feedback, support and contributions. If a log does not work, or a check gets something wrong, please tell me.</p>
              {EMAIL && <a href={`mailto:${EMAIL}?subject=LLM%20Data%20Lab`} className="mt-6 inline-block max-w-full bg-white px-5 py-3.5 text-lg font-extrabold tracking-tight text-klein wrap-anywhere hover:bg-lime hover:text-night sm:text-2xl">{EMAIL}</a>}
              <p className="mt-5 flex flex-wrap gap-x-7 gap-y-2 text-lg font-extrabold tracking-tight">
                <a className="underline underline-offset-4 hover:text-lime" href={`${REPO}/issues`}>Report a problem</a>
                <a className="underline underline-offset-4 hover:text-lime" href={`${REPO}/pulls`}>Contribute code</a>
              </p>
              <p className="mt-4 max-w-lg text-[15px] leading-snug">Please do not send private logs. A small made-up example is enough.</p>
            </div>
          </div>
        </div>
        <p className="label pb-2">mit licence, early research software</p>
      </Poster>
    </main>
  );
}
