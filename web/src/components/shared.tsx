import type { ReactNode } from "react";

export const ink = "#181B20",
  slate = "#555E6B",
  grid = "#E3E6EB";
export const cobalt = "#1B4F72",
  rust = "#B93829",
  ochre = "#B7791F";
export const fmt = (x: number | null | undefined, digits = 2) =>
  x == null ? "—" : x.toFixed(digits);
export const pct = (x: number | null | undefined, digits = 1) =>
  x == null ? "—" : (x * 100).toFixed(digits) + "%";
export function Figure({
  number,
  title,
  children,
}: {
  number: number;
  title: string;
  children: ReactNode;
}) {
  return (
    <figure className="panel">
      <figcaption>
        <span className="eyebrow">Figure {number}</span>
        <h3>{title}</h3>
      </figcaption>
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
  label,
  title,
  children,
}: {
  label: string;
  title: string;
  children: ReactNode;
}) {
  return (
    <header className="section-heading">
      <span className="eyebrow">{label}</span>
      <h2>{title}</h2>
      <p>{children}</p>
    </header>
  );
}
