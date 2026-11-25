import { Reveal } from "./Reveal";

export function Container({
  children,
  className = "",
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div className={`mx-auto w-full max-w-container px-6 md:px-10 ${className}`}>
      {children}
    </div>
  );
}

/** Mono eyebrow label with a cobalt tick, used above section headings. */
export function Eyebrow({
  children,
  className = "",
  dot = true,
}: {
  children: React.ReactNode;
  className?: string;
  dot?: boolean;
}) {
  return (
    <Reveal
      as="span"
      className={`inline-flex items-center gap-2.5 font-mono text-mono-label uppercase text-muted ${className}`}
    >
      {dot && (
        <span
          aria-hidden
          className="h-1.5 w-1.5 rounded-full bg-cobalt shadow-[0_0_10px_2px_rgba(45,91,255,0.6)]"
        />
      )}
      {children}
    </Reveal>
  );
}

/** A thin cobalt-to-transparent hairline divider. */
export function Hairline({ className = "" }: { className?: string }) {
  return (
    <div
      aria-hidden
      className={`h-px w-full bg-gradient-to-r from-transparent via-white/10 to-transparent ${className}`}
    />
  );
}
