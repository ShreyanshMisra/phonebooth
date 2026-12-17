import { Evidence } from "./components/Evidence";
import { useEffect, useLayoutEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { validateBundle, type WebBundle } from "./types/phonebooth";
import { TopNav } from "./components/TopNav";
import { HeroAndOptOut } from "./components/HeroAndOptOut";
import { DrillReplayLab } from "./components/DrillReplayLab";
import { ScoutingQuadrant } from "./components/ScoutingQuadrant";
import { SurvivalAndScheme } from "./components/SurvivalAndScheme";
import { ModelsAndBoard } from "./components/ModelsAndBoard";
import "./style.css";

function App() {
  const [data, setData] = useState<WebBundle>();
  const [error, setError] = useState(false);
  const [pair, setPair] = useState<[number, number]>([57137, 57148]);
  const [loadCount, setLoadCount] = useState(0);
  useEffect(() => {
    const embedded = document.getElementById("bundle")?.textContent;
    if (embedded) {
      try {
        setData(validateBundle(JSON.parse(embedded)));
      } catch {
        setError(true);
      }
      return;
    }
    const controller = new AbortController();
    fetch(import.meta.env.BASE_URL + "data/web_bundle.json", {
      signal: controller.signal,
    })
      .then((response) => {
        if (!response.ok) throw new Error("Dataset request failed");
        return response.json() as Promise<WebBundle>;
      })
      .then(validateBundle)
      .then(setData)
      .catch(() => {
        if (!controller.signal.aborted) setError(true);
      });
    return () => controller.abort();
  }, []);
  useEffect(() => {
    if (data && location.hash)
      document.getElementById(location.hash.slice(1))?.scrollIntoView();
  }, [data]);
  useLayoutEffect(() => {
    if (!data) return;
    function cards() {
      for (const table of document.querySelectorAll<HTMLTableElement>(
        "main table",
      )) {
        const heads = table.tHead?.rows[0].cells;
        if (heads)
          for (const row of table.tBodies[0].rows)
            for (const cell of row.cells)
              cell.dataset.label = heads[cell.cellIndex]?.innerText ?? "";
      }
    }
    cards();
    const watch = new MutationObserver(cards);
    watch.observe(document.querySelector("main")!, {
      subtree: true,
      childList: true,
    });
    return () => watch.disconnect();
  }, [data]);
  function load(id: number, slot: 0 | 1) {
    setPair(([a, b]) => (slot === 0 ? [id, b] : [a, id]));
    setLoadCount((count) => count + 1);
    window.history.replaceState(null, "", "#drill-lab");
    document
      .getElementById("drill-lab")
      ?.scrollIntoView({ behavior: "smooth" });
  }
  return (
    <>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <TopNav players={data?.players ?? []} />
      <main id="main" className="page">
        {data ? (
          <>
            <HeroAndOptOut data={data} />
            <DrillReplayLab
              data={data}
              pair={pair}
              setPair={setPair}
              loadCount={loadCount}
            />
            <ScoutingQuadrant players={data.players} load={load} />
            <SurvivalAndScheme data={data} />
            <ModelsAndBoard data={data} load={load} />
            <Evidence data={data} />
          </>
        ) : (
          <p role="status" className="loading">
            {error
              ? "The research bundle could not be loaded. Reload to try again."
              : "Loading the research bundle…"}
          </p>
        )}
      </main>
      {data && (
        <footer>
          <div className="page footer-content">
            <h2>Works Cited and Data</h2>
            <ol>
              <li>
                <strong>NFL Big Data Bowl 2027 Dataset.</strong> NFL Combine
                positional drill tracking, Combine measurables and
                regular-season player-tracking frames.
              </li>
              <li>
                <strong>
                  <a href="https://github.com/nflverse/nflverse-data">
                    nflverse
                  </a>{" "}
                  &amp; <a href="https://ftnfantasy.com/data">FTN Data</a>.
                </strong>{" "}
                Participation tables and FTN pass-rush and play charting adapted
                under{" "}
                <a href="https://creativecommons.org/licenses/by-sa/4.0/">
                  CC BY-SA 4.0
                </a>
                .
              </li>
              <li>
                <strong>
                  <a href="https://www.pro-football-reference.com/">
                    Pro Football Reference
                  </a>
                  .
                </strong>{" "}
                External regular-season pressure tallies used to check agreement
                outside the dataset.
              </li>
            </ol>
            <nav aria-label="Project resources">
              <a href="https://phoneboothnfl.vercel.app/submission/source.zip">
                Source package
              </a>
              <a href="https://phoneboothnfl.vercel.app/submission/companion.html">
                Offline companion
              </a>
              <a href="https://phoneboothnfl.vercel.app/">
                Interactive companion
              </a>
              <a href="https://github.com/ShreyanshMisra/phonebooth">
                Project repository
              </a>
            </nav>
          </div>
        </footer>
      )}
    </>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
