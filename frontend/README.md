# Frontend

Vite + React + TypeScript + Tailwind. Needs Node 20 or newer.

```sh
npm install
npm run dev      # http://localhost:5173
npm run build    # type-checks, then writes dist/
```

`src/landing/` is the landing page. Its numbers are copied by hand, so update them if the sources change:

- `src/data/benchmark.ts` from `docs/assets/tool_sim_dev/*.csv`
- `src/data/realLogs.ts` from section 1 of `docs/real_logs_report.md`
- `src/data/largeLog.ts` from `docs/large_log_benchmark.md`

`.github/workflows/pages.yml` publishes the page to GitHub Pages after each merge to `main` that changes this folder.

`src/assets/*.webp` are screenshots of the studio with its made-up example. Retake them when the studio changes. The fonts in `src/fonts/` are under the SIL Open Font License.
