import type { ReactNode } from "react";

export const ink = "#181B20",
  slate = "#555E6B",
  grid = "#E3E6EB";
export const cobalt = "#1B4F72",
  rust = "#B93829",
  ochre = "#B7791F";
export const fmt = (x: number | null | undefined, digits = 2) =>
  x == null ? "N/A" : x.toFixed(digits);
export const pct = (x: number | null | undefined, digits = 1) =>
  x == null ? "N/A" : (x * 100).toFixed(digits) + "%";
export function Figure({
  title,
  children,
}: {
  title: string;
  children: ReactNode;
}) {
  return (
    <figure className="panel">
      <h3>{title}</h3>
      {children}
    </figure>
  );
}
export function Tabs<T extends string>({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: readonly (readonly [T, string])[];
  value: T;
  onChange: (value: T) => void;
}) {
  return (
    <div className="tabs" role="group" aria-label={label}>
      {options.map(([key, text]) => (
        <button
          key={key}
          aria-pressed={value === key}
          onClick={() => onChange(key)}
        >
          {text}
        </button>
      ))}
    </div>
  );
}
export function SectionHeading({
  title,
  children,
}: {
  title: string;
  children: ReactNode;
}) {
  return (
    <header className="section-heading">
      <h2>{title}</h2>
      <p>{children}</p>
    </header>
  );
}
