import { Container, Eyebrow } from "./ui/primitives";
import { Reveal, Stagger, RevealItem } from "./ui/Reveal";
import { CountUp } from "./ui/CountUp";

/** All figures are PLACEHOLDERS — value=null renders the "[stat]" label.
 *  Replace with real, defensible numbers before publishing. Do not invent. */
const STATS = [
  { placeholder: "[stat]", caption: "[describe — e.g. seats monitored per feed]" },
  { placeholder: "[stat]", caption: "[describe — e.g. frames scored per second]" },
  { placeholder: "[stat]", caption: "[describe — e.g. review latency]" },
  { placeholder: "[stat]", caption: "[describe — e.g. evidence clips retained]" },
];

export function Impact() {
  return (
    <section
      aria-label="Impact"
      className="border-y border-hairline bg-ink/40 py-24 md:py-28"
    >
      <Container>
        <div className="max-w-2xl">
          <Eyebrow className="mb-5">By the numbers</Eyebrow>
          <Reveal delay={0.05}>
            <h2 className="text-balance font-serif text-h2 font-light text-chalk">
              Measured where it matters.
            </h2>
          </Reveal>
          <Reveal delay={0.1}>
            <p className="mt-4 text-caption text-slate">
              Figures below are placeholders pending institutional pilots.
            </p>
          </Reveal>
        </div>

        <Stagger className="mt-14 grid grid-cols-2 gap-x-6 gap-y-10 md:grid-cols-4">
          {STATS.map((s, i) => (
            <RevealItem key={i}>
              <div className="font-serif text-[clamp(2.5rem,5vw,4rem)] font-light leading-none text-chalk">
                <CountUp value={null} placeholder={s.placeholder} />
              </div>
              <p className="mt-3 text-caption leading-snug text-muted">
                {s.caption}
              </p>
            </RevealItem>
          ))}
        </Stagger>
      </Container>
    </section>
  );
}
