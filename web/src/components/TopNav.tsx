import { useEffect, useState } from "react";
import { buildGmBoardCsv } from "../utils/physics";
import type { Player } from "../types/phonebooth";

const links = [
  ["overview", "Overview"],
  ["drill-lab", "Drill Replay"],
  ["scouting", "Scouting"],
  ["survival", "Survival"],
  ["models", "Models & Board"],
  ["evidence", "Appendix"],
];

export function TopNav({ players }: { players: Player[] }) {
  const [active, setActive] = useState("overview");
  useEffect(() => {
    if (!players.length) return;
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.find((entry) => entry.isIntersecting);
        if (visible) setActive(visible.target.id);
      },
      { rootMargin: "-56px 0px -65% 0px" },
    );
    links.forEach(([id]) => {
      const target = document.getElementById(id);
      if (target) observer.observe(target);
    });
    return () => observer.disconnect();
  }, [players]);
  function download() {
    const url = URL.createObjectURL(
      new Blob([buildGmBoardCsv(players)], { type: "text/csv;charset=utf-8" }),
    );
    const link = document.createElement("a");
    link.href = url;
    link.download = "phone-booth-gm-board.csv";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return (
    <header className="topbar">
      <div className="nav-layout">
        <a
          href="#overview"
          className="wordmark text-[15.5px] sm:text-[17px] font-semibold whitespace-nowrap"
        >
          Pass Rush in a Phone Booth
        </a>
        <nav aria-label="Monograph">
          {links.map(([id, name]) => (
            <a
              key={id}
              href={"#" + id}
              aria-current={active === id ? "location" : undefined}
            >
              {name}
            </a>
          ))}
        </nav>
        <button
          className="primary export"
          disabled={!players.length}
          onClick={download}
        >
          <span aria-hidden="true">↓</span>{" "}
          <span className="sm:hidden">Export CSV</span>
          <span className="hidden sm:inline">Export GM Board (CSV)</span>
        </button>
      </div>
    </header>
  );
}
