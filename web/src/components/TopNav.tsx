import { GITHUB_REPO_URL, KAGGLE_WRITEUP_URL } from "./shared";

export type ToolTab = "replay" | "scatter" | "board" | "simulator";

const TABS: readonly { id: ToolTab; label: string }[] = [
  { id: "replay", label: "Replay Lab" },
  { id: "scatter", label: "Scatter Explorer" },
  { id: "board", label: "Scouting Board" },
  { id: "simulator", label: "Draft Screen Simulator" },
];

export function TopNav({
  activeTab,
  onSelectTab,
}: {
  activeTab: ToolTab;
  onSelectTab: (tab: ToolTab) => void;
}) {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-sm">
      <div className="mx-auto flex h-16 max-w-[1400px] items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
        {/* Left: minimal brand mark */}
        <button
          type="button"
          onClick={() => onSelectTab("replay")}
          className="flex items-center gap-2.5 text-left focus:outline-none"
        >
          <span
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md text-xs font-bold tracking-tight text-white"
            style={{ backgroundColor: "#16425B" }}
            aria-hidden="true"
          >
            PB
          </span>
          <span className="flex flex-col">
            <span className="text-[15px] font-bold leading-tight tracking-tight text-slate-900">
              Phone Booth Explorer
            </span>
            <span className="text-[11px] font-medium leading-tight text-slate-500">
              2023–25 NFL Combine DT Lab
            </span>
          </span>
        </button>

        {/* Center: 4 clean tool tabs */}
        <nav
          aria-label="Explorer tools"
          className="hidden items-center gap-1 md:flex"
        >
          {TABS.map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => onSelectTab(tab.id)}
                className={`relative rounded-md px-3.5 py-2 text-[13.5px] font-medium transition-colors ${
                  active
                    ? "bg-slate-100 text-[#16425B] font-semibold"
                    : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
                }`}
              >
                {tab.label}
                {active && (
                  <span
                    className="absolute inset-x-3 -bottom-[13px] h-[2px] rounded-full"
                    style={{ backgroundColor: "#16425B" }}
                  />
                )}
              </button>
            );
          })}
        </nav>

        {/* Right: ONLY two crisp icon links */}
        <div className="flex items-center gap-1.5">
          <a
            href={KAGGLE_WRITEUP_URL}
            target="_blank"
            rel="noopener noreferrer"
            aria-label="Read Kaggle Writeup"
            title="Kaggle Writeup"
            className="group relative flex h-9 w-9 items-center justify-center rounded-md text-slate-600 transition-colors hover:bg-slate-100 hover:text-[#20BEFF]"
          >
            <svg
              viewBox="0 0 24 24"
              className="h-[19px] w-[19px] fill-current"
              aria-hidden="true"
            >
              <path d="M18.825 23.859c-.022.092-.117.141-.281.141h-3.139c-.187 0-.351-.082-.492-.248l-5.178-6.589-1.448 1.374v5.111c0 .235-.117.352-.351.352H5.505c-.236 0-.354-.117-.354-.352V.353c0-.233.118-.353.354-.353h2.431c.234 0 .351.12.351.353v14.343l6.203-6.272c.165-.165.33-.246.495-.246h3.239c.144 0 .236.06.285.18.046.149.034.255-.036.315l-6.555 6.344 6.836 8.507c.095.104.117.208.07.358" />
            </svg>
          </a>
          <a
            href={GITHUB_REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            aria-label="View GitHub Repository"
            title="GitHub Repo"
            className="group relative flex h-9 w-9 items-center justify-center rounded-md text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-900"
          >
            <svg
              viewBox="0 0 24 24"
              className="h-[20px] w-[20px] fill-current"
              aria-hidden="true"
            >
              <path d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12" />
            </svg>
          </a>
        </div>
      </div>

      {/* Mobile tab strip */}
      <nav
        aria-label="Explorer tools mobile"
        className="flex overflow-x-auto border-t border-slate-100 px-3 py-1.5 md:hidden"
      >
        {TABS.map((tab) => {
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => onSelectTab(tab.id)}
              className={`shrink-0 rounded-md px-3 py-1.5 text-xs font-medium ${
                active
                  ? "bg-slate-100 font-semibold text-[#16425B]"
                  : "text-slate-600"
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </nav>
    </header>
  );
}
