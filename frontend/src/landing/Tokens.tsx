import { useState, type PointerEvent } from "react";
import { TOKEN_COUNTS } from "../data/tokenCounts";

const TOP = 110_000;
const STEP = 1_024;
const LIMITS = [8_192, 16_384, 32_768, 65_536];
const n = (v: number) => v.toLocaleString("en-US");

/** One bar per real conversation, cut at a limit the visitor chooses. */
export default function Tokens() {
  const [picked, setPicked] = useState(0);
  const [limit, setLimit] = useState(32_768);
  const { label, counts } = TOKEN_COUNTS[picked];
  const total = counts.reduce((a, b) => a + b, 0);
  const lost = counts.reduce((sum, c) => sum + Math.max(0, c - limit), 0);
  const fit = counts.filter((c) => c <= limit).length;
  const share = (lost / total) * 100;
  // A mouse can drag the line on the chart itself. Touch keeps scrolling the page and uses the slider.
  const drag = (e: PointerEvent<HTMLDivElement>) => {
    if (e.pointerType !== "mouse" || !(e.buttons & 1)) return;
    if (e.type === "pointerdown") e.currentTarget.setPointerCapture(e.pointerId);
    const box = e.currentTarget.getBoundingClientRect();
    const value = Math.round(((box.bottom - e.clientY) / box.height) * (TOP / STEP)) * STEP;
    setLimit(Math.min(Math.floor(TOP / STEP) * STEP, Math.max(STEP, value)));
  };
  return (
    <div className="my-auto grid items-center gap-10 py-10 lg:grid-cols-[1fr_1.35fr] lg:gap-14">
      <div>
        <h2 className="huge text-[clamp(3.5rem,8vw,8rem)]">Will it <i className="text-lime">fit?</i></h2>
        <p className="mt-6 max-w-md text-lg leading-snug">Text past a model's token limit is usually cut off in training. The studio counts with your model's own tokenizer, so you know before you train.</p>
        <p className="label mb-2 mt-7 text-lime">pick a tokenizer</p>
        <div role="group" aria-label="Tokenizer" className="flex flex-wrap gap-2">
          {TOKEN_COUNTS.map((t, i) => <button key={t.model} type="button" title={t.model} aria-pressed={i === picked} onClick={() => setPicked(i)} className={`px-3.5 py-2 font-extrabold tracking-tight ${i === picked ? "bg-lime text-night" : "bg-bone/10 hover:bg-bone/25"}`}>{t.label}</button>)}
        </div>
        <p className="mt-5 max-w-md text-[15px] leading-snug text-bone/80">In the studio you can also type any model name from Hugging Face, or use your own tokenizer.json. It downloads only that file, and your log is never sent.</p>
      </div>
      <div>
        <div aria-live="polite">
          <p className="huge text-[clamp(2.6rem,5.2vw,5rem)] tabular-nums"><span className="text-lime">{fit}</span> of {counts.length} fit.</p>
          <p className="mt-3 min-h-[4.2em] max-w-2xl text-lg leading-snug sm:min-h-[2.8em]">{lost ? <>Cutting the rest at {n(limit)} tokens would lose <strong className="font-extrabold text-[#ff4a43]">{share < 0.1 ? "less than 0.1" : share.toFixed(1)}%</strong> of the {n(total)} tokens {label} counts.</> : <>Nothing is cut at {n(limit)} tokens. {label} counts {n(total)} tokens in all.</>}</p>
        </div>
        <div className="relative mt-6 h-[clamp(13rem,36svh,24rem)] cursor-ns-resize select-none border-b border-bone/40" onPointerDown={drag} onPointerMove={drag} role="img" aria-label={`Length of ${counts.length} conversations, from ${n(Math.min(...counts))} to ${n(Math.max(...counts))} tokens`}>
          <div className="flex h-full items-end gap-px sm:gap-[2px]">
            {counts.map((c, i) => (
              <span key={i} className="length flex flex-1 flex-col justify-end bg-[#ff4a43]" style={{ height: `${(c / TOP) * 100}%` }}>
                <span className="bg-lime" style={{ height: `${Math.min(1, limit / c) * 100}%` }} />
              </span>
            ))}
          </div>
          <div className="pointer-events-none absolute inset-x-0 h-[3px] translate-y-1/2 bg-bone" style={{ bottom: `${(limit / TOP) * 100}%` }}>
            <span className="label absolute bottom-full left-0 bg-bone px-2 py-1 text-night">limit {n(limit)}</span>
          </div>
        </div>
        <p className="label mt-2 flex flex-wrap justify-between gap-x-6"><span>one bar = one conversation</span><span><span className="text-lime">fits</span> / <span className="text-[#ff4a43]">cut off</span></span></p>
        <div className="mt-5 flex flex-wrap items-center gap-x-5 gap-y-3">
          <label className="flex min-w-56 flex-1 items-center gap-3"><span className="font-extrabold tracking-tight">Token limit</span>
            <input type="range" min={STEP} max={TOP} step={STEP} value={limit} aria-valuetext={`${n(limit)} tokens`} onChange={(e) => setLimit(Number(e.target.value))} className="h-6 min-w-0 flex-1 cursor-pointer accent-lime" />
          </label>
          <div role="group" aria-label="Common limits" className="flex flex-wrap gap-2">
            {LIMITS.map((v) => <button key={v} type="button" aria-pressed={v === limit} onClick={() => setLimit(v)} className={`px-3 py-2 font-extrabold tabular-nums tracking-tight ${v === limit ? "bg-bone text-night" : "bg-bone/10 hover:bg-bone/25"}`}>{n(v)}</button>)}
          </div>
        </div>
        <p className="mt-5 max-w-2xl text-[15px] leading-snug text-bone/80">Real counts for the 101 conversations exported from our 200-record OpenHands sample, which are long coding-agent runs. Markers added by a chat template are not counted.</p>
      </div>
    </div>
  );
}
