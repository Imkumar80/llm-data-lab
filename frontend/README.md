# Frontend

Vite + React + TypeScript + Tailwind. Needs Node 20 or newer.

```sh
npm install
npm run dev      # http://localhost:5173
npm run build    # type-checks, then writes dist/
```

`src/landing/` is the landing page. `src/data/benchmark.ts` holds the benchmark numbers, copied from
`docs/assets/tool_sim_dev/*.csv`; update it if those files change. The `#/studio` route is a placeholder
until the Trajectory Studio is built.
