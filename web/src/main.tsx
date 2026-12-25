import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { validateBundle, type Player, type WebBundle } from "./types/phonebooth";
import { TopNav, type ToolTab } from "./components/TopNav";
import { ReplayLab } from "./components/ReplayLab";
import { ScatterExplorer } from "./components/ScatterExplorer";
import { ScoutingBoard } from "./components/ScoutingBoard";
import { DraftScreenSimulator } from "./components/DraftScreenSimulator";
import { PlayerDrawer } from "./components/PlayerDrawer";
import "./style.css";

function App() {
  const [data, setData] = useState<WebBundle>();
  const [error, setError] = useState(false);
  const [activeTab, setActiveTab] = useState<ToolTab>("replay");
  const [pair, setPair] = useState<[number, number]>([57137, 57148]);
  const [loadCount, setLoadCount] = useState(0);
  const [inspected, setInspected] = useState<Player | null>(null);

  useEffect(() => {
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

  function handleLoadReplay(nflId: number, slot: 0 | 1) {
    setPair(([a, b]) => (slot === 0 ? [nflId, b] : [a, nflId]));
    setLoadCount((c) => c + 1);
    setInspected(null);
    setActiveTab("replay");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  return (
    <div className="min-h-screen bg-white text-slate-900">
      <a
        href="#workspace"
        className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:rounded-md focus:bg-white focus:px-3 focus:py-2 focus:text-xs focus:font-semibold focus:shadow-md"
      >
        Skip to workspace
      </a>

      <TopNav activeTab={activeTab} onSelectTab={setActiveTab} />

      <main
        id="workspace"
        className="mx-auto max-w-[1400px] px-4 py-6 sm:px-6 lg:px-8"
      >
        {data ? (
          <>
            {activeTab === "replay" && (
              <ReplayLab
                data={data}
                pair={pair}
                setPair={setPair}
                loadCount={loadCount}
                onInspectPlayer={setInspected}
              />
            )}
            {activeTab === "scatter" && (
              <ScatterExplorer data={data} onInspectPlayer={setInspected} />
            )}
            {activeTab === "board" && (
              <ScoutingBoard data={data} onInspectPlayer={setInspected} />
            )}
            {activeTab === "simulator" && (
              <DraftScreenSimulator
                data={data}
                onInspectPlayer={setInspected}
              />
            )}

            <PlayerDrawer
              player={inspected}
              pocketPlayers={data.trench_pitch.pocket_collapse.players}
              onClose={() => setInspected(null)}
              onLoadReplay={handleLoadReplay}
            />
          </>
        ) : (
          <div
            role="status"
            className="flex min-h-[320px] items-center justify-center rounded-xl border border-slate-200 bg-slate-50 text-sm font-medium text-slate-600"
          >
            {error
              ? "Unable to load NFL Combine DT dataset. Reload to try again."
              : "Loading 2023–25 NFL Combine DT Lab dataset…"}
          </div>
        )}
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
