import { Container } from "./ui/primitives";
import { Reveal, Stagger, RevealItem } from "./ui/Reveal";
import { techIcons } from "./icons/techIcons";

/** Real stack only — no fabricated customer logos. Marks are tinted a uniform
 *  silver so no single brand color dominates. */
export function BuiltOnStrip() {
  return (
    <section
      aria-label="Technology PY-DAMON is built on"
      className="border-y border-hairline bg-ink/40 py-12"
    >
      <Container>
        <Reveal
          as="span"
          className="mb-8 block text-center font-mono text-mono-label uppercase text-slate"
        >
          Built on open, proven computer-vision tooling
        </Reveal>

        <Stagger
          stagger={0.07}
          className="mx-auto flex max-w-4xl flex-wrap items-center justify-center gap-x-10 gap-y-6 md:justify-between"
        >
          {techIcons.map((t) => (
            <RevealItem
              key={t.label}
              className="group flex items-center gap-2.5 text-silver/55 transition-colors duration-300 hover:text-chalk"
            >
              <svg
                viewBox="0 0 24 24"
                className="h-6 w-6 shrink-0"
                fill="currentColor"
                aria-hidden
              >
                <path d={t.path} />
              </svg>
              <span className="whitespace-nowrap font-mono text-caption tracking-tight">
                {t.label}
              </span>
            </RevealItem>
          ))}
        </Stagger>
      </Container>
    </section>
  );
}
