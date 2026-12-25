export const NAVY = "#16425B";
export const CRIMSON = "#B83227";
export const AMBER = "#B45309";
export const INK = "#111827";
export const CHARCOAL = "#374151";
export const SLATE = "#64748B";
export const TICK = "#4B5563";
export const SPINE = "#CBD5E1";
export const GRID = "#E5E7EB";
export const SURFACE = "#F8FAFC";
export const WHITE = "#FFFFFF";

// Backwards-compatible aliases used by canvas engine
export const cobalt = NAVY;
export const rust = CRIMSON;
export const ochre = AMBER;
export const ink = INK;
export const slate = SLATE;
export const grid = GRID;

export const fmt = (x: number | null | undefined, digits = 2) =>
  x == null || !Number.isFinite(x) ? "—" : x.toFixed(digits);

export const pct = (x: number | null | undefined, digits = 1) =>
  x == null || !Number.isFinite(x) ? "—" : (x * 100).toFixed(digits) + "%";

export const pickLabel = (pick: number | null | undefined) =>
  pick == null ? "UDFA" : `Pk ${Math.round(pick)}`;

export const KAGGLE_WRITEUP_URL =
  "https://kaggle.com/competitions/nfl-big-data-bowl-2027/writeups/phonebooth";
export const GITHUB_REPO_URL = "https://github.com/ShreyanshMisra/phonebooth";
