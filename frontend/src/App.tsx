import { useEffect, useState } from "react";
import Landing from "./landing/Landing";

function useHashRoute(): string {
  const [route, setRoute] = useState(() => location.hash || "#/");
  useEffect(() => {
    const onChange = () => setRoute(location.hash || "#/");
    addEventListener("hashchange", onChange);
    return () => removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

export default function App() {
  const route = useHashRoute();
  if (route.startsWith("#/studio")) {
    return (
      <main className="grid min-h-svh place-items-center bg-night p-8 text-bone">
        <div className="max-w-xl">
          <p className="label mb-4">trajectory studio</p>
          <h1 className="huge text-6xl">Next <span className="ital">build.</span></h1>
          <p className="mt-6 text-lg">The studio needs its API first. It is built after the landing page is approved.</p>
          <a className="label mt-8 inline-block underline" href="#/">back to start</a>
        </div>
      </main>
    );
  }
  return <Landing />;
}
