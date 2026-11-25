import { Container, Eyebrow } from "./ui/primitives";
import { Reveal, Stagger, RevealItem } from "./ui/Reveal";
import { SeatsIcon, EyeIcon, EvidenceIcon } from "./icons/ui";

const CARDS = [
  {
    icon: SeatsIcon,
    title: "One proctor, many seats",
    body: "A single invigilator cannot watch every student at once. Attention is finite; the room is not.",
  },
  {
    icon: EyeIcon,
    title: "Glances go unseen",
    body: "A phone in a lap, a laptop tilted out of view — brief device use slips past even a careful proctor.",
  },
  {
    icon: EvidenceIcon,
    title: "No reviewable record",
    body: "When something is suspected, there is rarely a timestamped clip to review calmly after the fact.",
  },
];

export function Problem() {
  return (
    <section id="problem" className="py-24 md:py-32">
      <Container>
        <div className="mx-auto max-w-prose text-center">
          <Eyebrow className="mb-5 justify-center">The problem</Eyebrow>
          <Reveal delay={0.05}>
            <h2 className="text-balance font-serif text-h2 font-light text-chalk">
              Manual invigilation misses things.{" "}
              <span className="text-muted">
                Not through fault — through limits.
              </span>
            </h2>
          </Reveal>
          <Reveal delay={0.1}>
            <p className="mx-auto mt-6 text-pretty text-body text-muted">
              The longer an exam runs, the harder sustained attention becomes.
              PY-DAMON does not replace the proctor — it watches alongside them
              and raises attention only where it is warranted.
            </p>
          </Reveal>
        </div>

        <Stagger className="mt-16 grid gap-4 md:grid-cols-3">
          {CARDS.map((c) => (
            <RevealItem
              key={c.title}
              className="rounded-2xl border border-hairline bg-surface p-7"
            >
              <span className="flex h-11 w-11 items-center justify-center rounded-xl border border-hairline bg-white/[0.02] text-cobalt-soft">
                <c.icon className="h-5 w-5" />
              </span>
              <h3 className="mt-5 font-serif text-h3 text-chalk">{c.title}</h3>
              <p className="mt-2.5 text-caption leading-relaxed text-muted">
                {c.body}
              </p>
            </RevealItem>
          ))}
        </Stagger>
      </Container>
    </section>
  );
}
