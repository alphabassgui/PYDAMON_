import { Container, Eyebrow } from "./ui/primitives";
import { Reveal, Stagger, RevealItem } from "./ui/Reveal";
import { LockIcon, HumanIcon, EvidenceIcon } from "./icons/ui";

const CARDS = [
  {
    icon: LockIcon,
    title: "Runs locally",
    body: "Processing happens on the machine in the exam hall. No footage is uploaded to a cloud service.",
  },
  {
    icon: EvidenceIcon,
    title: "Your footage stays yours",
    body: "Video and event logs remain on the school's own machine. Evidence is retained under the institution's own policy.",
  },
  {
    icon: HumanIcon,
    title: "A human decides",
    body: "PY-DAMON raises attention; it never accuses. Every outcome rests with a person who reviews the flag.",
  },
];

export function PrivacyEthics() {
  return (
    <section id="privacy" className="py-24 md:py-32">
      <Container>
        <div className="mx-auto max-w-prose text-center">
          <Eyebrow className="mb-5 justify-center">Privacy &amp; ethics</Eyebrow>
          <Reveal delay={0.05}>
            <h2 className="text-balance font-serif text-h2 font-light text-chalk">
              Serious tooling, handled responsibly.
            </h2>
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
