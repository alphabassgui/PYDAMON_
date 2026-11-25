import { Nav } from "@/components/Nav";
import { Hero } from "@/components/Hero";
import { BuiltOnStrip } from "@/components/BuiltOnStrip";
import { Problem } from "@/components/Problem";
import { HowItWorks } from "@/components/HowItWorks";
import { CapabilitiesBento } from "@/components/CapabilitiesBento";
import { Impact } from "@/components/Impact";
import { PrivacyEthics } from "@/components/PrivacyEthics";
import { FAQ } from "@/components/FAQ";
import { CTA } from "@/components/CTA";
import { Footer } from "@/components/Footer";
import { CursorGlow } from "@/components/ui/CursorGlow";

export default function Home() {
  return (
    <>
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-[100] focus:rounded-lg focus:bg-cobalt focus:px-4 focus:py-2 focus:text-caption focus:text-white"
      >
        Skip to content
      </a>

      <CursorGlow />
      <Nav />

      <main id="main">
        <Hero />
        <BuiltOnStrip />
        <Problem />
        <HowItWorks />
        <CapabilitiesBento />
        <Impact />
        <PrivacyEthics />
        <FAQ />
        <CTA />
      </main>

      <Footer />
    </>
  );
}
